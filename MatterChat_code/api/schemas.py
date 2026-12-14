from __future__ import annotations

from pydantic import BaseModel, Field


class RagNeighborInfo(BaseModel):
    index: int
    formula: str
    score: float


class RagStatus(BaseModel):
    enabled: bool = False
    ready: bool = False
    train_db: str = ""
    train_size: int = 0
    top_k: int = 2
    error: str = ""
    index_building: bool = False
    index_done: int = 0
    index_total: int = 0
    index_remaining: int = 0


class PropertyCacheStatus(BaseModel):
    enabled: bool = False
    dir: str = ""
    structures: int = 0
    entries: int = 0


class Mat2VecStatus(BaseModel):
    enabled: bool = True
    ready: bool = False
    weights_present: bool = False
    vocab_size: int = 0
    has_output_embeddings: bool = False
    model_path: str = ""
    error: str = ""


class HeplainConceptStatus(BaseModel):
    enabled: bool = True
    ready: bool = False
    vectors_present: bool = False
    n_concepts: int = 0
    n_formulas: int = 0
    embedding_path: str = ""
    error: str = ""
    note: str = ""


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str | None = None
    mp_api_key_configured: bool = False
    rag: RagStatus | None = None
    property_cache: PropertyCacheStatus | None = None
    mat2vec: Mat2VecStatus | None = None
    heplain: HeplainConceptStatus | None = None


class MaterialInfo(BaseModel):
    session_id: str
    formula: str
    space_group: str | None = None
    source: str
    cif_path: str | None = None


class CreateSessionFromCifRequest(BaseModel):
    cif_content: str = Field(..., description="CIF 文件文本内容")


class FetchMpRequest(BaseModel):
    query: str = Field(..., description="化学式 Fe2O3 或 mp-id mp-149")
    pick: int = Field(1, ge=1, description="化学式有多条候选时选择序号")
    list_only: bool = Field(False, description="true 时只返回候选列表，不下载")


class MpHitItem(BaseModel):
    index: int
    material_id: str
    formula_pretty: str
    space_group: str
    energy_above_hull: float | None
    is_stable: bool | None


class FetchMpResponse(BaseModel):
    session_id: str | None = None
    material: MaterialInfo | None = None
    hits: list[MpHitItem] = Field(default_factory=list)


class ChatRequest(BaseModel):
    session_id: str
    question: str
    zh: bool = Field(True, description="是否将中文关键词映射为英文 prompt")
    use_rag: bool = Field(
        False,
        description="是否启用相似材料 RAG 融合（需配置 MATTERCHAT_RAG_TRAIN_DB）",
    )


class ChatResponse(BaseModel):
    session_id: str
    question: str
    en_prompt: str
    mapped: bool
    answer: str
    formula: str
    rag_used: bool = False
    model_answer: str | None = None
    rag_property: str | None = None
    rag_neighbors: list[RagNeighborInfo] = Field(default_factory=list)
    cache_hit: bool = False
    sisso_used: bool = False
    gibbs_per_atom: float | None = None
    gibbs_temp_k: float | None = None
    melting_used: bool = False
    melting_point_k: float | None = None
    melting_point_c: float | None = None
    kappa_used: bool = False
    kappa_wm_k: float | None = None
    kappa_temp_k: float | None = None


class ChatAsyncStartRequest(BaseModel):
    session_id: str
    question: str
    zh: bool = True
    use_rag: bool = False


class ChatAsyncStartResponse(BaseModel):
    job_id: str
    status: str = "queued"


class ChatJobStatusResponse(BaseModel):
    job_id: str
    status: str
    elapsed_sec: float = 0.0
    question: str = ""
    result: ChatResponse | None = None
    error: str = ""


class ChatJobCancelResponse(BaseModel):
    job_id: str
    cancelled: bool
    status: str


class Mat2VecHit(BaseModel):
    word: str
    score: float


class Mat2VecQueryRequest(BaseModel):
    query: str
    topn: int = Field(10, ge=1, le=50)


class Mat2VecRecommendRequest(BaseModel):
    application: str
    topn: int = Field(15, ge=1, le=50)
    formulas_only: bool = True


class Mat2VecAnalogyRequest(BaseModel):
    a: str
    b: str
    c: str
    topn: int = Field(5, ge=1, le=20)


class Mat2VecQueryResponse(BaseModel):
    query: str = ""
    resolved: str | dict = ""
    formulas_only: bool | None = None
    used_output_embeddings: bool | None = None
    a: str | None = None
    b: str | None = None
    c: str | None = None
    hits: list[Mat2VecHit] = Field(default_factory=list)


class HeplainHit(BaseModel):
    word: str
    score: float
    count: int = 0


class HeplainQueryResponse(BaseModel):
    query: str = ""
    resolved: str = ""
    kind: str = ""
    formulas_only: bool | None = None
    n_formulas: int | None = None
    note: str = ""
    hits: list[HeplainHit] = Field(default_factory=list)


class MeltingInverseRequest(BaseModel):
    target: str
    unit: str = "K"
    topn: int = Field(12, ge=1, le=40)
    window_k: float | None = Field(None, ge=10, le=2000)


class MeltingInverseHit(BaseModel):
    formula: str
    tm_pred_k: float
    tm_exp_k: float | None = None
    delta_k: float
    prototype: str
    source: str
    bond_length_a: float | None = None
    bond_density_a3: float | None = None
    phillips_ionicity: float | None = None
    note: str = ""
    constraint_species: list[str] = Field(default_factory=list)


class MeltingInverseResponse(BaseModel):
    target_k: float
    target_c: float
    hint: str = ""
    hits: list[MeltingInverseHit] = Field(default_factory=list)


class MeltingFromCifRequest(BaseModel):
    cif_content: str
    target_k: float | None = Field(None, ge=100, le=8000)
    window_k: float = Field(250, ge=10, le=2000)
    oxide_only: bool = True


class MeltingEvalResult(BaseModel):
    ok: bool = True
    formula: str = ""
    space_group: str | None = None
    elements: list[str] = Field(default_factory=list)
    has_oxygen: bool = False
    has_mo_bonds: bool = False
    is_cubic: bool = False
    is_oxide: bool = False
    method: str | None = None
    tm_pred_k: float | None = None
    tm_pred_c: float | None = None
    target_k: float | None = None
    delta_k: float | None = None
    keep: bool = False
    window_k: float | None = None
    bond_length_a: float | None = None
    bond_density_a3: float | None = None
    phillips_ionicity: float | None = None
    n_bonds: int | None = None
    disclaimer_zh: str = ""
    error: str | None = None


class MeltingLoopPlanRequest(BaseModel):
    formula: str
    target_k: float | None = Field(None, ge=100, le=8000)
    num_materials: int = Field(2, ge=1, le=4)


class MeltingLoopPlanResponse(BaseModel):
    formula: str
    metals: list[str]
    known_species: list[str]
    sc: str = "prototype"
    prototype: str | None = None
    num_materials: int = 2
    target_k: float | None = None
    hint: str = ""
    composition: str | None = None
    pin_atom_types: bool = False
    bond_species: str | None = None
    natm_range: list[int] | None = None
    n_atoms: int | None = None


class MeltingPrototypeRequest(BaseModel):
    formula: str
    prototype: str | None = None
    bond_length_a: float | None = Field(None, ge=1.5, le=3.5)
    target_k: float | None = Field(None, ge=100, le=8000)
    window_k: float = Field(250, ge=10, le=2000)


class MeltingPrototypeStructure(MeltingEvalResult):
    index: int = 1
    filename: str = ""
    jobId: str = ""
    prototype: str = ""
    decoration: str = ""
    a_init_A: float | None = None
    cif_content: str = ""
    n_atoms: int | None = None


class MeltingPrototypeResponse(BaseModel):
    ok: bool = True
    mode: str = "prototype"
    formula: str
    prototype: str
    hint: str = ""
    target_k: float | None = None
    window_k: float | None = None
    n_keep: int = 0
    n_total: int = 0
    structures: list[MeltingPrototypeStructure] = Field(default_factory=list)
