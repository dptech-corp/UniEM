from .registry import model_entrypoints
from .registry import is_model
import copy

def build_postprocessor(config, **kwargs):
    return Postprocessor(config, **kwargs)#model_entrypoints(model_name)(config, **kwargs)

class Postprocessor(object):
    def __init__(self, config, available_head_list, **kwargs):
        self.config = config
        self.topology = {}
        self.postprocessor_dict = {}
        self.execution_order = {}
        self.available_head_list = available_head_list
        self.kwargs = kwargs
        self.build_topology()

    def __call__(self, input_dict, results_dict, device, execute_pp_groups=[]):
        NO_PP_SET = False
        if len(execute_pp_groups)==0:
            NO_PP_SET = True
            execute_pp_groups = ['DEFAULT']
        
        pp_results = {}
        for pp_group in execute_pp_groups:
            for postprocessor_name in self.execution_order[pp_group]: 
                results_dict.update(self.postprocessor_dict[pp_group][postprocessor_name](input_dict, results_dict, device))
            pp_results[pp_group] = results_dict['output']

        if NO_PP_SET:
            return pp_results['DEFAULT']
        return pp_results

    def build_topology(self):
        # 根据配置建立拓扑图
        # 1.14:增加了多个后处理拓扑图（pp_groups）的嵌套

        self.execution_order = {}
        self.topology = {}

        if 'DEFAULT' in self.config.keys():
            pp_groups_configs = copy.deepcopy(self.config)
            if isinstance(pp_groups_configs["DEFAULT"], str):
                pp_groups_configs["DEFAULT"] = pp_groups_configs[pp_groups_configs["DEFAULT"]]
        else:
            pp_groups_configs = {"DEFAULT": copy.deepcopy(self.config)}

        for pp_group_name, pp_group_config in pp_groups_configs.items():
            postprocessor_list = pp_group_config['NAME']
            self.postprocessor_dict[pp_group_name] = {}
            self.execution_order[pp_group_name] = []
            self.topology[pp_group_name] = {}
            topo_count = {}
            decrease_dict = {}
            for postprocessor_name in postprocessor_list:
                postprocessor_config = pp_group_config[postprocessor_name.upper()]
                self.topology[pp_group_name][postprocessor_name] = postprocessor_config['PRECURSOR']
                for precursor in postprocessor_config['PRECURSOR']:
                    if precursor not in self.available_head_list+pp_group_config['NAME']:
                        raise ValueError(f'Unkown precursor or head: {precursor}')
                topo_count[postprocessor_name] = len([x for x in self.topology[pp_group_name][postprocessor_name] if x in pp_group_config['NAME']])
                decrease_dict[postprocessor_name] = []

            for postprocessor_name in postprocessor_list:
                for precursor_name in self.topology[pp_group_name][postprocessor_name]:
                    if precursor_name in postprocessor_list:
                        decrease_dict[precursor_name].append(postprocessor_name)
            
            for _ in range(len(postprocessor_list)):
                for postprocessor_name in postprocessor_list:
                    if topo_count[postprocessor_name] == 0:
                        postprocessor_config = pp_group_config[postprocessor_name.upper()]
                        self.postprocessor_dict[pp_group_name][postprocessor_name] = model_entrypoints(postprocessor_name)(postprocessor_config, **self.kwargs)
                        self.execution_order[pp_group_name].append(postprocessor_name)
                        for precursor in decrease_dict[postprocessor_name]:
                            if precursor in postprocessor_list:
                                topo_count[precursor] -= 1
                        topo_count[postprocessor_name] = -1
                            
            for postprocessor_name in postprocessor_list:
                if topo_count[postprocessor_name] > 0:
                    print(topo_count)
                    raise ValueError(f'Circle detected in postprocessor topology')
    
    def get_heads_from_pp_groups(self, pp_group_names):
        if 'DEFAULT' in self.config.keys():
            pp_groups_configs = copy.deepcopy(self.config)
            if isinstance(pp_groups_configs["DEFAULT"], str):
                pp_groups_configs["DEFAULT"] = pp_groups_configs[pp_groups_configs["DEFAULT"]]
        else:
            pp_groups_configs = {"DEFAULT": copy.deepcopy(self.config)}
        
        head_name_lists = []
        if pp_group_names == []:
            pp_group_names = ['DEFAULT']
        for pp_group_name in pp_group_names:
            for hlist in self.topology[pp_group_name].values():
                head_name_lists.extend(hlist)
        head_name_lists = [x for x in head_name_lists if x.endswith("_head")]
        return head_name_lists
            
    def get_all_pipeline_names(self):
        return list(self.execution_order.keys())