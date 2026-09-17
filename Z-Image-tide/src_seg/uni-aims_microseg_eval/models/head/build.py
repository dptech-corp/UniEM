from .registry import model_entrypoints
from .registry import is_model

def build_head(config, *args, **kwargs):
    model_name = config['NAME']
    if not is_model(model_name):
        raise ValueError(f'Unkown model: {model_name}')
    if 'nin' in kwargs:
        config['NIN'] = kwargs['nin']
        kwargs.pop('nin')

    body = model_entrypoints(model_name)(config, *args, **kwargs)
    return body

def build_multihead(config, *args, **kwargs):
    heads = {}
    for model_name in config['NAME']:
        cfg = config[model_name.upper()]
        if not is_model(model_name):
            raise ValueError(f'Unkown model: {model_name}')
        if 'nin' in kwargs:
            cfg['NIN'] = kwargs['nin']
            #kwargs.pop('nin')

        head = model_entrypoints(model_name)(cfg, *args, **kwargs)
        heads[model_name] = head
    return heads
