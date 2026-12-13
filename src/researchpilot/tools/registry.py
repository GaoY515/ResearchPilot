"""从带类型注解的函数生成工具说明，统一校验和分发。"""
import inspect

from pydantic import ConfigDict, ValidationError, create_model

_registry = {}


def tool(fn):
    name = fn.__name__
    if name in _registry or not fn.__doc__:
        raise ValueError(f"重复注册或缺少说明: {name}")
    fields = {}
    for p in inspect.signature(fn).parameters.values():
        if p.annotation is inspect.Parameter.empty:
            raise TypeError(f"{p.name} 缺少类型")
        default = ... if p.default is inspect.Parameter.empty else p.default
        fields[p.name] = (p.annotation, default)
    schema = create_model(name, __config__=ConfigDict(extra="forbid", strict=True), **fields)
    _registry[name] = (fn, schema)
    return fn


def descriptions():
    return [
        {"type": "function", "function": {
            "name": name, "description": inspect.getdoc(fn),
            "parameters": schema.model_json_schema(),
        }}
        for name, (fn, schema) in _registry.items()
    ]


def dispatch(name, arguments, approve=None):
    if name not in _registry:
        return {"error": "未注册的工具"}
    fn, schema = _registry[name]
    try:
        args = schema.model_validate_json(arguments).model_dump()
        if name == "write_file" and (not approve or not approve(args)):
            return {"error": "用户未确认写入"}
        if name == "run_lstm" and (not approve or not approve({"training": args})):
            return {"error": "用户未确认训练"}
        return {"result": fn(**args)}
    except ValidationError as exc:
        return {"error": "参数错误", "details": exc.errors(include_input=False, include_url=False)}
    except (ValueError, TimeoutError) as exc:
        return {"error": str(exc)[:300]}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}：工具执行失败，请检查网络或文件状态"}
