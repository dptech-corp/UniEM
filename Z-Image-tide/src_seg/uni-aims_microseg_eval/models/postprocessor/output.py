from .registry import register_postprocessor


@register_postprocessor
def get_output_postprocessor(config):
    return Output_Postprocessor(config)
    
class Output_Postprocessor:
    def __init__(self, config, **kwargs):
        # super(Output_Postprocessor, self).__init__()
        self.config = config
        self.kwargs = kwargs

    def __call__(self, input_dict, results_dict, device):
        output_dict = {}
        for key, value in results_dict.items():
           
            if key in self.config['PRECURSOR']:
                
                output_dict.update(value) 
        
        return {'output': output_dict}