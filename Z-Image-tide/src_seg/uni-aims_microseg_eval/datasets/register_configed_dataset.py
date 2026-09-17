# 默认dataset是在import时自动注册的，但这样无法使用config配置dataset
# 如果在build期间注册，则multigpu时会重复注册
# 所以需要一个函数，在load config之后启动trainer之前，注册dataset
from .registration.register_SEM_scenario_lmdb import (
    register_sem_scenario_train_lmdb,
    register_sem_scenario_benchmark_lmdb,
    register_crack_train_lmdb,
    register_crack_benchmark_lmdb,
    register_agglomeration_benchmark_lmdb,
    register_agglomeration_train_lmdb,
    register_direction_train_lmdb,
    register_direction_benchmark_lmdb
)

from .registration.register_nebula import (
    register_nebula_sem_instance
)

from .registration.register_PPSeg import (
    register_poreseg_instance,
    register_particleseg_instance
)

from .registration.register_SEM_scenario_patchSAM_lmdb import (
    register_sem_scenario_patchSAM_train_lmdb,
    register_sem_scenario_patchSAM_benchmark_lmdb,
)

def register_configed_dataset(cfg):
    # 将 OmegaConf ListConfig 转换为 Python 列表，避免字符串被拆分成字符
    train_datasets = list(cfg.DATASETS.TRAIN) if cfg.DATASETS.TRAIN else []
    test_datasets = list(cfg.DATASETS.TEST) if cfg.DATASETS.TEST else []
    dataset_names = train_datasets + test_datasets
    for dataset_name in dataset_names:
        if dataset_name == "SEMScenario_benchmark_lmdb":
            register_sem_scenario_benchmark_lmdb(cfg)
        elif dataset_name == "SEMScenario_train_lmdb":
            register_sem_scenario_train_lmdb(cfg)
        elif dataset_name == "Nebula_train":
            register_nebula_sem_instance(cfg, split='train')
        elif dataset_name == "Nebula_benchmark":
            register_nebula_sem_instance(cfg, split='benchmark')
        elif dataset_name == "Crack_train":
            register_crack_train_lmdb(cfg)
        elif dataset_name == "Crack_benchmark":
            register_crack_benchmark_lmdb(cfg)
        elif dataset_name == "Agglomeration_train":
            register_agglomeration_train_lmdb(cfg)
        elif dataset_name == "Agglomeration_benchmark":
            register_agglomeration_benchmark_lmdb(cfg)
        elif dataset_name == "Direction_train":
            register_direction_train_lmdb(cfg)
        elif dataset_name == "Direction_benchmark":
            register_direction_benchmark_lmdb(cfg)   
        elif dataset_name == "PoreSeg_train":
            register_poreseg_instance(cfg, split='train')
        elif dataset_name == "PoreSeg_benchmark":
            register_poreseg_instance(cfg, split='benchmark')
        elif dataset_name == "ParticleSeg_train":
            register_particleseg_instance(cfg, split='train')
        elif dataset_name == "ParticleSeg_benchmark":
            register_particleseg_instance(cfg, split='benchmark')
        elif dataset_name == "SEMScenario_patchSAM_benchmark_lmdb":
            register_sem_scenario_patchSAM_benchmark_lmdb(cfg)
        elif dataset_name == "SEMScenario_patchSAM_train_lmdb":
            register_sem_scenario_patchSAM_train_lmdb(cfg)
        else:
            raise ValueError(f"Dataset {dataset_name} registration not supported.")