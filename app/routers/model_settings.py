"""大模型配置接口：读取、保存、测试连接、拉取模型列表。"""
from fastapi import APIRouter, HTTPException, Response

from ..schemas import (
    LLMKeyResponse,
    LLMModelsRequest,
    LLMModelsResponse,
    LLMSettingsResponse,
    LLMSettingsUpdate,
    LLMTestRequest,
    LLMTestResult,
)
from ..services import llm, llm_settings

router = APIRouter(tags=["model-settings"])


@router.get("/settings/llm", response_model=LLMSettingsResponse)
def get_llm_settings() -> LLMSettingsResponse:
    return LLMSettingsResponse(**llm_settings.describe())


@router.get("/settings/llm/key", response_model=LLMKeyResponse)
def get_llm_key(response: Response) -> LLMKeyResponse:
    """返回当前生效的完整 Key，供配置弹窗显示；禁止缓存。"""
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    return LLMKeyResponse(api_key=llm_settings.load().api_key)


@router.put("/settings/llm", response_model=LLMSettingsResponse)
def save_llm_settings(req: LLMSettingsUpdate) -> LLMSettingsResponse:
    try:
        llm_settings.save(req.model_dump())
    except llm_settings.ConfigError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return LLMSettingsResponse(**llm_settings.describe())


@router.post("/settings/llm/reset", response_model=LLMSettingsResponse)
def reset_llm_settings() -> LLMSettingsResponse:
    """删除页面保存的配置，恢复 .env。"""
    llm_settings.reset()
    return LLMSettingsResponse(**llm_settings.describe())


@router.post("/settings/llm/test", response_model=LLMTestResult)
async def test_llm(req: LLMTestRequest) -> LLMTestResult:
    """用表单里的临时配置测试，不落盘。"""
    try:
        cfg = llm_settings.draft(**req.model_dump())
    except llm_settings.ConfigError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        latency, probe = await llm.test_connection(
            cfg.base_url, cfg.api_key, cfg.model, cfg.timeout
        )
    except llm.LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e

    return LLMTestResult(
        latency_ms=latency,
        message=f"连接成功（{probe}）",
        model=cfg.model,
    )


@router.post("/settings/llm/models", response_model=LLMModelsResponse)
async def list_llm_models(req: LLMModelsRequest) -> LLMModelsResponse:
    try:
        cfg = llm_settings.draft(
            base_url=req.base_url,
            api_key=req.api_key,
            model=llm.current_model() or "probe",
            timeout=req.timeout,
        )
    except llm_settings.ConfigError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        models = await llm.list_models(cfg.base_url, cfg.api_key, req.timeout)
    except llm.LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e

    return LLMModelsResponse(models=models)
