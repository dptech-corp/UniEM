from .registry import model_entrypoints
from .registry import is_model

def build_decoder(config, **kwargs):
    model_name = config['NAME']
    if not is_model(model_name):
        raise ValueError(f'Unkown model: {model_name}')
    return model_entrypoints(model_name)(config, **kwargs)

def build_multidecoder(config, *args, **kwargs):
    decoders = {}
    for model_name in config['NAME']:
        cfg = config[model_name.upper()]
        decoder_name = cfg['NAME'].lower()
        if not is_model(decoder_name):
            raise ValueError(f'Unkown decoder: {decoder_name}')
        decoder = model_entrypoints(decoder_name)(cfg, *args, **kwargs)
        decoders[model_name] = decoder
    return decoders