from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

# 从 MatterChat_code/.env 加载 MP_API_KEY 等（不覆盖已有环境变量）
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
except ImportError:
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.is_file():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v

from api.schemas import (
    ChatAsyncStartRequest,
    ChatAsyncStartResponse,
    ChatJobCancelResponse,
    ChatJobStatusResponse,
    ChatRequest,
    ChatResponse,
    CreateSessionFromCifRequest,
    FetchMpRequest,
    FetchMpResponse,
    HealthResponse,
    HeplainConceptStatus,
    HeplainQueryResponse,
    MaterialInfo,
    Mat2VecAnalogyRequest,
    Mat2VecQueryRequest,
    Mat2VecQueryResponse,
    Mat2VecRecommendRequest,
    Mat2VecStatus,
    MeltingEvalResult,
    MeltingFromCifRequest,
    MeltingInverseRequest,
    MeltingInverseResponse,
    MeltingLoopPlanRequest,
    MeltingLoopPlanResponse,
    MeltingPrototypeRequest,
    MeltingPrototypeResponse,
    MeltingPrototypeStructure,
    MpHitItem,
    RagNeighborInfo,
    RagStatus,
    PropertyCacheStatus,
)
from api.chat_jobs import ChatJobManager
from api.service import MatterChatService, _CODE_ROOT, load_structure_from_cif_text

service = MatterChatService(
    config_path=os.environ.get("MATTERCHAT_CONFIG", "./config/inference_MatterChat.yaml"),
    mp_out_dir=os.environ.get("MATTERCHAT_MP_OUT_DIR", "./data_sample"),
    mp_api_key=os.environ.get("MP_API_KEY", ""),
)
chat_jobs = ChatJobManager(service)


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.chdir(_CODE_ROOT)
    preload = os.environ.get("MATTERCHAT_PRELOAD", "0") == "1"
    if preload:
        service.ensure_model()
    yield


app = FastAPI(
    title="MatterChat API",
    description="材料结构问答后端，供微信小程序等客户端调用",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("MATTERCHAT_CORS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _hits_to_items(hits) -> list[MpHitItem]:
    return [
        MpHitItem(
            index=i,
            material_id=h.material_id,
            formula_pretty=h.formula_pretty,
            space_group=h.space_group,
            energy_above_hull=h.energy_above_hull,
            is_stable=h.is_stable,
        )
        for i, h in enumerate(hits, start=1)
    ]


def _chat_response(session_id: str, result: dict) -> ChatResponse:
    session = service.get_session(session_id)
    neighbors = [RagNeighborInfo(**n) for n in result.get("rag_neighbors") or []]
    return ChatResponse(
        session_id=session_id,
        question=result["question"],
        en_prompt=result["en_prompt"],
        mapped=result["mapped"],
        answer=result["answer"],
        formula=session.formula,
        rag_used=bool(result.get("rag_used")),
        model_answer=result.get("model_answer"),
        rag_property=result.get("rag_property"),
        rag_neighbors=neighbors,
        cache_hit=bool(result.get("cache_hit")),
        sisso_used=bool(result.get("sisso_used")),
        gibbs_per_atom=result.get("gibbs_per_atom"),
        gibbs_temp_k=result.get("gibbs_temp_k"),
        melting_used=bool(result.get("melting_used")),
        melting_point_k=result.get("melting_point_k"),
        melting_point_c=result.get("melting_point_c"),
        kappa_used=bool(result.get("kappa_used")),
        kappa_wm_k=result.get("kappa_wm_k"),
        kappa_temp_k=result.get("kappa_temp_k"),
    )


@app.get("/api/health", response_model=HealthResponse)
def health():
    from api.heplain_concept_store import get_store as heplain_store
    from api.mat2vec_store import get_store

    rag_st = service.rag_store.status()
    pc_st = service.property_cache.status()
    return HealthResponse(
        status="ok",
        model_loaded=service.model_loaded,
        device=service.device,
        mp_api_key_configured=bool(service.mp_api_key),
        rag=RagStatus(**rag_st),
        property_cache=PropertyCacheStatus(**pc_st),
        mat2vec=Mat2VecStatus(**get_store().status()),
        heplain=HeplainConceptStatus(**heplain_store().status()),
    )


def _mat2vec_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, ImportError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


@app.get("/api/mat2vec/health", response_model=Mat2VecStatus)
def mat2vec_health():
    from api.mat2vec_store import get_store

    return Mat2VecStatus(**get_store().status())


@app.post("/api/mat2vec/similar", response_model=Mat2VecQueryResponse)
def mat2vec_similar(body: Mat2VecQueryRequest):
    from api.mat2vec_store import get_store

    try:
        return Mat2VecQueryResponse(**get_store().similar(body.query, topn=body.topn))
    except Exception as e:
        raise _mat2vec_http_error(e) from e


@app.post("/api/mat2vec/recommend", response_model=Mat2VecQueryResponse)
def mat2vec_recommend(body: Mat2VecRecommendRequest):
    from api.mat2vec_store import get_store

    try:
        return Mat2VecQueryResponse(**get_store().recommend(
            body.application,
            topn=body.topn,
            formulas_only=body.formulas_only,
        ))
    except Exception as e:
        raise _mat2vec_http_error(e) from e


@app.post("/api/mat2vec/analogy", response_model=Mat2VecQueryResponse)
def mat2vec_analogy(body: Mat2VecAnalogyRequest):
    from api.mat2vec_store import get_store

    try:
        return Mat2VecQueryResponse(**get_store().analogy(body.a, body.b, body.c, topn=body.topn))
    except Exception as e:
        raise _mat2vec_http_error(e) from e


@app.get("/api/heplain/health", response_model=HeplainConceptStatus)
def heplain_health():
    from api.heplain_concept_store import get_store as get_heplain_store

    return HeplainConceptStatus(**get_heplain_store().status())


@app.post("/api/heplain/similar", response_model=HeplainQueryResponse)
def heplain_similar(body: Mat2VecQueryRequest):
    from api.heplain_concept_store import get_store as get_heplain_store

    try:
        return HeplainQueryResponse(**get_heplain_store().similar(body.query, topn=body.topn))
    except Exception as e:
        raise _mat2vec_http_error(e) from e


@app.post("/api/heplain/recommend", response_model=HeplainQueryResponse)
def heplain_recommend(body: Mat2VecRecommendRequest):
    from api.heplain_concept_store import get_store as get_heplain_store

    try:
        return HeplainQueryResponse(**get_heplain_store().recommend(
            body.application,
            topn=body.topn,
            formulas_only=body.formulas_only,
        ))
    except Exception as e:
        raise _mat2vec_http_error(e) from e


@app.post("/api/melting/inverse", response_model=MeltingInverseResponse)
def melting_inverse(body: MeltingInverseRequest):
    from oxide_inverse import parse_melting_target, recommend_oxides

    try:
        tm_k = parse_melting_target(body.target, unit=body.unit)
        return MeltingInverseResponse(**recommend_oxides(tm_k, topn=body.topn, window_k=body.window_k))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/melting/loop-plan", response_model=MeltingLoopPlanResponse)
def melting_loop_plan(body: MeltingLoopPlanRequest):
    from oxide_inverse import melting_loop_plan as _plan

    try:
        return MeltingLoopPlanResponse(
            **_plan(body.formula, target_k=body.target_k, num_materials=body.num_materials)
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/melting/prototype", response_model=MeltingPrototypeResponse)
def melting_prototype(body: MeltingPrototypeRequest):
    from oxide_prototype import melting_prototype_loop

    try:
        data = melting_prototype_loop(
            body.formula,
            prototype=body.prototype,
            bond_length_a=body.bond_length_a,
            target_k=body.target_k,
            window_k=body.window_k,
        )
        structs = [MeltingPrototypeStructure(**row) for row in data["structures"]]
        return MeltingPrototypeResponse(
            ok=True,
            mode="prototype",
            formula=data["formula"],
            prototype=data["prototype"],
            hint=data.get("hint") or "",
            target_k=data.get("target_k"),
            window_k=data.get("window_k"),
            n_keep=int(data.get("n_keep") or 0),
            n_total=int(data.get("n_total") or 0),
            structures=structs,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/melting/from-cif", response_model=MeltingEvalResult)
def melting_from_cif(body: MeltingFromCifRequest):
    from oxide_melting import evaluate_structure_melting

    try:
        # Chu 立方判据看晶胞几何；不要 primitive 化，否则岩盐会被收成菱方
        structure = load_structure_from_cif_text(body.cif_content, primitive=False)
        return MeltingEvalResult(
            **evaluate_structure_melting(
                structure,
                target_k=body.target_k,
                window_k=body.window_k,
                oxide_only=body.oxide_only,
            )
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/session/upload-cif", response_model=MaterialInfo)
async def upload_cif_json(body: CreateSessionFromCifRequest):
    try:
        session = service.create_session_from_cif_text(body.cif_content, source="upload")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return MaterialInfo(**service.session_to_info(session))


@app.post("/api/session/upload-cif-file", response_model=MaterialInfo)
async def upload_cif_file(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        cif_text = raw.decode("utf-8", errors="replace")
        session = service.create_session_from_cif_text(cif_text, source="upload")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return MaterialInfo(**service.session_to_info(session))


@app.post("/api/session/fetch-mp", response_model=FetchMpResponse)
def fetch_mp(body: FetchMpRequest):
    try:
        session, hits = service.fetch_mp(body.query, pick=body.pick, list_only=body.list_only)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    resp = FetchMpResponse(hits=_hits_to_items(hits))
    if session is not None:
        resp.session_id = session.session_id
        resp.material = MaterialInfo(**service.session_to_info(session))
    return resp


@app.get("/api/session/{session_id}", response_model=MaterialInfo)
def get_session(session_id: str):
    try:
        session = service.get_session(session_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return MaterialInfo(**service.session_to_info(session))


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    try:
        result = service.chat(
            body.session_id,
            body.question,
            zh=body.zh,
            use_rag=body.use_rag,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    return _chat_response(body.session_id, result)


@app.post("/api/chat/async", response_model=ChatAsyncStartResponse)
def chat_async_start(body: ChatAsyncStartRequest):
    try:
        service.get_session(body.session_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e

    job_id = chat_jobs.start(
        body.session_id,
        body.question,
        zh=body.zh,
        use_rag=body.use_rag,
    )
    return ChatAsyncStartResponse(job_id=job_id, status="queued")


@app.get("/api/chat/jobs/{job_id}", response_model=ChatJobStatusResponse)
def chat_job_status(job_id: str):
    job = chat_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")

    payload = chat_jobs.status_dict(job)
    result = None
    if payload.get("result"):
        result = _chat_response(job.session_id, payload["result"])
    return ChatJobStatusResponse(
        job_id=payload["job_id"],
        status=payload["status"],
        elapsed_sec=payload["elapsed_sec"],
        question=payload.get("question", ""),
        result=result,
        error=payload.get("error", ""),
    )


@app.post("/api/chat/jobs/{job_id}/cancel", response_model=ChatJobCancelResponse)
def chat_job_cancel(job_id: str):
    job = chat_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")

    cancelled = chat_jobs.cancel(job_id)
    job = chat_jobs.get(job_id)
    return ChatJobCancelResponse(
        job_id=job_id,
        cancelled=cancelled,
        status=job.status if job else "unknown",
    )
