_model_entrypoints = {}


def register_backbone(model_name):
    def register_model(fn):
        _model_entrypoints[model_name] = fn
        return fn
    return register_model

def register_model(model_name):
    def register_model_inner(fn):
        _model_entrypoints[model_name] = fn
    return register_model_inner

def model_entrypoints(model_name):
    return _model_entrypoints[model_name]

def is_model(model_name):
    return model_name in _model_entrypoints
