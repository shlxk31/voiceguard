"""
api/demo_app.py

Simple browser UI for testing the voice authorisation flow end to end, using
your own microphone. Separate from main.py (which is the streaming/WebSocket
API) so neither disturbs the other.

    .venv/bin/uvicorn src.api.demo_app:app --port 8900
    open http://127.0.0.1:8900

Flow mirrors the SecureVoice product:
  1. Enrol   -- record a few samples of your voice; the same enrolment
                pipeline as the full app checks each clip (quality, duplicate,
                synthetic, same-speaker) before building the voiceprint
  2. Order   -- record one sample. There is NO amount picker any more: the
                user used to choose how strict the check was, which defeats
                the point of a risk engine. Nothing about the request moves
                the bar; the thresholds are fixed on validation data.
  3. Decide  -- the shared engine (risk/assessment.py: safeguards, then the
                trained fusion model) gives one of five verdicts. The page
                still contrasts "speaker verification only" (ECAPA alone at
                its own validated threshold) with "all layers", which is the
                point this demo exists to make.

Single enrolment in its own database (data/demo_app.db), so resetting this
harness never touches accounts in the full app.
"""

import logging
from pathlib import Path

import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse

from ..auth import signal
from ..auth.service import VoiceAuthService
from ..context.profile import ProfileStore
from ..detector.aasist_l import AasistLDetector
from ..nlu.understand import CommandUnderstanding
from ..risk.assessment import RiskAssessor, AUTHENTICATED, REJECTED, INSUFFICIENT
from ..risk.calibration import load_calibrators
from ..risk.fusion import FusionModel

SAMPLE_RATE = 16000
ROOT = Path(__file__).resolve().parent.parent.parent
USER = "demo_app_user"

app = FastAPI(title="SecureVoice — two-layer demo")
_models = {}
log = logging.getLogger("securevoice.demo")


@app.exception_handler(Exception)
async def _unhandled(request, exc: Exception):
    # Always JSON so the page can show the failure; nothing is approved on this path.
    log.exception("unhandled error on %s", request.url.path)
    code = 503 if isinstance(exc, FileNotFoundError) else 500
    return JSONResponse({"error": f"Server error, nothing was approved: {exc}"}, status_code=code)


def _decode(data: bytes) -> np.ndarray:
    """Decode any browser/uploaded audio (webm/opus, wav, m4a...) to 16k mono."""
    return signal.decode(data).audio


def _cals():
    if "cals" not in _models:
        live = ROOT / "models" / "calibrators_live.json"
        _models["cals"] = load_calibrators(live if live.exists() else ROOT / "models" / "calibrators.json")
    return _models["cals"]


def _store() -> ProfileStore:
    if "store" not in _models:
        st = ProfileStore(ROOT / "data" / "demo_app.db")
        st.create_user(USER, "Demo user")
        _models["store"] = st
    return _models["store"]


def _svc() -> VoiceAuthService:
    if "svc" not in _models:
        _models["svc"] = VoiceAuthService(_store(), _cals())
    return _models["svc"]


def _fusion() -> FusionModel:
    if "fusion" not in _models:
        _models["fusion"] = FusionModel()
    return _models["fusion"]


def _assessor() -> RiskAssessor:
    if "assessor" not in _models:
        _models["assessor"] = RiskAssessor(_fusion(), _cals())
    return _models["assessor"]


def _sv_only(sim, integrity) -> str:
    """ECAPA alone, at the cosine threshold that gives FAR = 1% on the fusion
    experiment's dev trials -- the fair 'speaker verification only' system."""
    if not integrity.usable:
        return INSUFFICIENT
    thr = _fusion().meta["ecapa_only_cos_threshold"]
    return AUTHENTICATED if sim is not None and sim >= thr else REJECTED


def _nlu():
    if "nlu" not in _models:
        _models["nlu"] = CommandUnderstanding(model_size="base", device="cpu")
    return _models["nlu"]


def _aasist_original():
    """The original benchmark checkpoint, shown for comparison only."""
    if "orig" not in _models:
        _models["orig"] = AasistLDetector(device="cpu")
    return _models["orig"]


@app.post("/api/enroll")
async def enroll(files: list[UploadFile] = File(...)):
    st = _store()
    st.clear_template(USER)            # this harness always starts a fresh voiceprint
    res = _svc().enroll(st.get_user(USER), [await f.read() for f in files])
    return JSONResponse(res, status_code=200 if res["enrolled"] else 422)


@app.post("/api/reset")
async def reset():
    _store().clear_template(USER)
    return {"reset": True}


@app.post("/api/verify")
async def verify(file: UploadFile = File(...)):
    u = _store().get_user(USER)
    if not u.enrolled:
        return JSONResponse({"error": "Enrol a voice first."}, status_code=400)
    try:
        a = _svc().analyse(await file.read())
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    replay = _svc().replay(a)
    heard = _nlu().understand(a.audio) if a.integrity.usable else None
    sim = _svc().similarity(u, a)
    raw = {"L1": sim, "L2": a.l2, "L3": a.l3, "L4": None}
    full = _assessor().assess(raw, l3_orig=a.l3_orig, integrity=a.integrity, replay=replay,
                              model_errors=a.model_errors)
    sv_only = _sv_only(sim, a.integrity)
    ev = {e.layer_id: e for e in full.evidence}

    _store().log_attempt(
        request_id="demo", user_id=USER, kind="verify", verdict=full.verdict,
        outcome=full.outcome, fused_llr=full.fused_llr, stake=None,
        layers={k: {"raw": e.raw_score, "llr": e.llr} for k, e in ev.items()},
        reasons=full.reasons, integrity=full.integrity or {},
        audio_sha256=a.decoded.sha256 if a.integrity.usable else "",
        fingerprint=a.embedding if a.integrity.usable else None, processing_ms=0)

    orig = None
    if a.l3_orig is not None:
        orig = {"spoof_score": a.l3_orig, "is_fake": bool(a.l3_orig > 0.9157),
                "latency_ms": a.timings_ms.get("L3_orig", 0.0)}
    l3_llr = ev["L3"].llr if ev["L3"].available else None
    return {
        "similarity": sim if sim is not None else 0.0,
        "l1_llr": ev["L1"].llr if ev["L1"].available else None,
        "trust": full.this_utterance_llr if full.this_utterance_llr is not None else 0.0,
        "min_trust": full.thresholds.tau_allow,
        "voice_matches": bool(ev["L1"].available and ev["L1"].llr > 0),
        "spoof_score": a.l3 if a.l3 is not None else 0.0,
        "spoof_llr": l3_llr,
        "is_fake": bool(l3_llr is not None and l3_llr < 0),
        "latency_ms": a.timings_ms.get("L3", 0.0),
        "verdict_sv_only": sv_only,
        "verdict": full.verdict,
        "approved_sv_only": sv_only == AUTHENTICATED,
        "approved_with_antispoof": full.verdict == AUTHENTICATED,
        "caught_only_by_antispoof": bool(sv_only == AUTHENTICATED and full.verdict != AUTHENTICATED),
        "reasons": full.reasons,
        "summary": full.summary(),
        "integrity": full.integrity,
        "transcript": heard.transcript if heard else "",
        "duration_s": len(a.audio) / SAMPLE_RATE,
        "original": orig,
    }


PAGE = """
<!doctype html><html><head><meta charset="utf-8">
<title>SecureVoice — two-layer test</title>
<style>
 body{font-family:-apple-system,system-ui,sans-serif;max-width:760px;margin:32px auto;
      padding:0 18px;color:#1a1a1a;line-height:1.5}
 h1{font-size:22px;margin-bottom:4px} .sub{color:#666;margin-bottom:26px;font-size:14px}
 .card{border:1px solid #ddd;border-radius:10px;padding:18px;margin-bottom:16px}
 .card h2{font-size:15px;margin:0 0 10px;text-transform:uppercase;letter-spacing:.5px;color:#444}
 button{font-size:14px;padding:9px 15px;border-radius:7px;border:1px solid #bbb;
        background:#fff;cursor:pointer;margin-right:7px}
 button.rec{background:#d33;color:#fff;border-color:#d33}
 button:disabled{opacity:.45;cursor:not-allowed}
 .status{font-size:13px;color:#666;margin-top:9px}
 .row{display:flex;justify-content:space-between;padding:7px 0;border-bottom:1px solid #f0f0f0}
 .row span:last-child{font-variant-numeric:tabular-nums;font-weight:600}
 .ok{color:#0a7d33} .bad{color:#c00}
 .verdict{padding:13px;border-radius:8px;margin-top:11px;font-weight:600;text-align:center}
 .approved{background:#e6f6ea;color:#0a7d33} .denied{background:#fdeaea;color:#c00}
 .highlight{background:#fff6e0;border:1px solid #f0c36d;padding:11px;border-radius:8px;
            margin-top:11px;font-size:14px}
 select,input{font-size:14px;padding:7px;border-radius:6px;border:1px solid #bbb}
 .muted{font-size:12px;color:#888;margin-top:8px}
</style></head><body>
<h1>SecureVoice — two-layer voice authorisation</h1>
<div class="sub">Layer 2: speaker verification (ECAPA-TDNN) &nbsp;·&nbsp;
 Layer 2.5: anti-spoofing (AASIST-L) &nbsp;·&nbsp; decided by the shared risk engine</div>

<div class="card">
 <h2>Step 1 — Enrol your voice</h2>
 <div>Record 4–5 clips of 6 s each, speaking continuously (at least 10 s of speech in total).</div>
 <div style="margin-top:11px">
  <button id="enrollBtn">Record enrolment clip</button>
  <button id="doEnroll" disabled>Enrol (0 clips)</button>
  <button id="resetBtn">Reset</button>
 </div>
 <div class="status" id="enrollStatus">Not enrolled yet.</div>
</div>

<div class="card">
 <h2>Step 2 — Place an order by voice</h2>
 <div>Say your order. There is no strictness setting: the thresholds are fixed on
  validation data, and the system decides.</div>
 <div style="margin-top:11px">
  <button id="testBtn" disabled>Record & check</button>
  <label class="muted">or upload a file:
   <input type="file" id="upload" accept="audio/*" disabled></label>
 </div>
 <div class="status" id="testStatus"></div>
</div>

<div class="card" id="results" style="display:none">
 <h2>Result</h2>
 <div id="out"></div>
</div>

<div class="muted">Tip: to see the anti-spoofing layer fire, upload a synthetic/
 AI-generated clip, or a spoof file from data/raw/asvspoof2019_la/.</div>

<script>
let enrolled=[], mediaRecorder, chunks=[];
const $=id=>document.getElementById(id);

async function record(seconds=4){
  const stream=await navigator.mediaDevices.getUserMedia({audio:true});
  return new Promise(res=>{
    chunks=[]; mediaRecorder=new MediaRecorder(stream);
    mediaRecorder.ondataavailable=e=>chunks.push(e.data);
    mediaRecorder.onstop=()=>{stream.getTracks().forEach(t=>t.stop());
      res(new Blob(chunks,{type:'audio/webm'}));};
    mediaRecorder.start();
    setTimeout(()=>mediaRecorder.stop(), seconds*1000);
  });
}

function countdown(el,btn,secs,label){
  btn.classList.add('rec'); let n=secs;
  el.textContent=label+' '+n+'s...';
  const t=setInterval(()=>{n--; if(n>0){el.textContent=label+' '+n+'s...';}
    else{clearInterval(t); btn.classList.remove('rec');}},1000);
}

$('enrollBtn').onclick=async()=>{
  $('enrollBtn').disabled=true;
  countdown($('enrollStatus'),$('enrollBtn'),6,'Recording enrolment clip —');
  const blob=await record(6);
  enrolled.push(blob);
  $('enrollStatus').textContent=enrolled.length+' clip(s) recorded.';
  $('doEnroll').textContent='Enrol ('+enrolled.length+' clips)';
  $('doEnroll').disabled=enrolled.length<1;
  $('enrollBtn').disabled=false;
};

$('doEnroll').onclick=async()=>{
  const fd=new FormData();
  enrolled.forEach((b,i)=>fd.append('files',b,'e'+i+'.webm'));
  $('enrollStatus').textContent='Enrolling...';
  const r=await fetch('/api/enroll',{method:'POST',body:fd});
  const j=await r.json();
  const why=(j.clips||[]).filter(c=>!c.accepted).map(c=>'clip '+(c.index+1)+': '+c.reason);
  enrolled=[]; $('doEnroll').textContent='Enrol (0 clips)'; $('doEnroll').disabled=true;
  if(!j.enrolled){$('enrollStatus').textContent=(j.error||'Enrolment failed.')+
    (why.length?' — '+why.join('; '):''); return;}
  $('enrollStatus').textContent='Enrolled with '+j.n_samples+' clip(s). Ready to test.'+
    (why.length?' Not used — '+why.join('; '):'');
  $('testBtn').disabled=false; $('upload').disabled=false;
};

$('resetBtn').onclick=async()=>{
  enrolled=[]; await fetch('/api/reset',{method:'POST'});
  $('enrollStatus').textContent='Not enrolled yet.';
  $('doEnroll').textContent='Enrol (0 clips)'; $('doEnroll').disabled=true;
  $('testBtn').disabled=true; $('upload').disabled=true;
  $('results').style.display='none';
};

$('testBtn').onclick=async()=>{
  $('testBtn').disabled=true;
  countdown($('testStatus'),$('testBtn'),6,'Recording order —');
  const blob=await record(6);
  await send(blob,'order.webm');
  $('testBtn').disabled=false;
};

$('upload').onchange=async e=>{
  if(e.target.files[0]) await send(e.target.files[0], e.target.files[0].name);
};

async function send(blob,name){
  $('testStatus').textContent='Analysing...';
  const fd=new FormData();
  fd.append('file',blob,name);
  const r=await fetch('/api/verify',{method:'POST',body:fd});
  const j=await r.json();
  if(j.error){$('testStatus').textContent=j.error; return;}
  $('testStatus').textContent='';
  render(j);
}

function render(j){
  const pct=x=>(x*100).toFixed(1);
  $('out').innerHTML=`
   <div class="row"><span>Layer 2 — voice similarity</span>
     <span class="${j.voice_matches?'ok':'bad'}">${j.similarity.toFixed(3)}</span></div>
   <div class="row"><span>Fused evidence, LLR (accept ≥ ${j.min_trust.toFixed(2)}, validated threshold)</span>
     <span class="${j.trust>=j.min_trust?'ok':'bad'}">${j.l1_llr==null?'—':(j.trust>=0?'+':'')+j.trust.toFixed(2)}</span></div>
   <div class="row"><span>Layer 2.5 — P(synthetic speech)</span>
     <span class="${j.is_fake?'bad':'ok'}">${j.spoof_score.toFixed(4)}</span></div>
   <div class="row"><span>Anti-spoofing verdict</span>
     <span class="${j.is_fake?'bad':'ok'}">${j.is_fake?'SYNTHETIC':'genuine human'}</span></div>
   <div class="row"><span>Inference latency</span>
     <span>${j.latency_ms.toFixed(0)} ms</span></div>
   <div class="verdict ${j.approved_sv_only?'approved':'denied'}">
     Speaker verification only → ${j.verdict_sv_only}</div>
   <div class="verdict ${j.approved_with_antispoof?'approved':'denied'}">
     All layers → ${j.verdict}</div>
   <div class="muted">${(j.summary||'').replace(/</g,'&lt;')}${j.transcript?' · heard “'+j.transcript.replace(/</g,'&lt;')+'”':''}</div>
   ${j.caught_only_by_antispoof?'<div class="highlight">This passed speaker '+
     'verification and was stopped <b>only</b> by the other security layers.</div>':''}
   ${j.original?renderRobust(j):
     '<div class="muted" style="margin-top:10px">Original-model comparison not available for unusable audio.</div>'}`;
  $('results').style.display='block';
}

function renderRobust(j){
  const o=j.original;
  const changed = o.is_fake !== j.is_fake;
  return `
   <div class="row" style="margin-top:14px;border-top:2px solid #ddd;padding-top:14px">
     <span><b>Original (studio-trained) model</b> — P(synthetic)</span>
     <span class="${o.is_fake?'bad':'ok'}">${o.spoof_score.toFixed(4)} (${o.is_fake?'SYNTHETIC':'genuine'})</span></div>
   <div class="row"><span><b>Domain-adapted model (used for decision)</b> — P(synthetic)</span>
     <span class="${j.is_fake?'bad':'ok'}">${j.spoof_score.toFixed(4)} (${j.is_fake?'SYNTHETIC':'genuine'})</span></div>
   ${changed?'<div class="highlight">The two models DISAGREE on this clip — '+
     (j.is_fake?'the adapted model caught something the original missed.':
     'the adapted model corrected a false alarm from the original (studio-trained) model on live microphone audio.')+
     '</div>':'<div class="muted" style="margin-top:8px">Both models agree on this clip.</div>'}`;
}
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return PAGE
