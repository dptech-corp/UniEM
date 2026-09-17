Polygon_key = "polygon"
Score_key = "score"

"""scenerio update 20250616"""

public = ["pubdt_cellpose_cell_image", "pubdt_omnipose_worm", "pubdt_TiO2_tem", "pubdt_NFFA-EUROPE_smooth_film", 
          "pubdt_NFFA-EUROPE_patterned_surface_array", "pubdt_NFFA-EUROPE_patterned_surface_rings_spiral",
          "pubdt_bacteria", "pubdt_NFFA-EUROPE_biological", "pubdt_NFFA-EUROPE_other_film", "pubdt_NFFA-EUROPE_tips",
          "pubdt_NFFA-EUROPE_entangled_nanowires", "pubdt_NFFA-EUROPE_patterned_surface_line_array",
          "pubdt_NFFA-EUROPE_nanowires_few", "pubdt_NFFA-EUROPE_patterned_surface_3d_edge_patterned", 
          "pubdt_NFFA-EUROPE_porous_sponge", "pubdt_NFFA-EUROPE_particle_film", "pubdt_nps", "pubdt_NFFA-EUROPE_pillar", 
          "pubdt_NFFA-EUROPE_particles_small_clusters", "pubdt_NFFA-EUROPE_particles_individal", "pubdt_emps", 
          "pubdt_dynamic_nuclear", "pubdt_NFFA-EUROPE_powder_zoomout", "pubdt_NFFA-EUROPE_powder_zoomin", 
          "pubdt_NFFA-EUROPE_patterned_surface_3d_line", "pubdt_NFFA-EUROPE_triangular_pillar", "pubdt_TiO2_sem", 
          "pubdt_cellpose_其他", "pubdt_NFFA-EUROPE_particles_dispersed", "pubdt_NFFA-EUROPE_aligned_fibres",
          "pubdt_nanowire-seg", "pubdt_LPBF", "pubdt_NFFA-EUROPE_MEMS_devices_and_electrodes",
          "pubdt_NFFA-EUROPE_particles_other_shape", "pubdt_omnipose_bact"]
scenario = ["s_多面体", "s_ebsd_IPF_FCC多晶亚晶结构", "s_qzl_sem_y2o3", "s_磁性材料", "s_碳管", "s_单个纳米碳管", 
            "s_qzl_sem_wo3_20kx", "s_qzl_sem_wo3_500x", "s_om_铁硫化合物_密集模糊", "s_负极杂质纤维线",
            "s_ebsd_IPF_FCC多晶晶粒取向", "s_细胞荧光染色", "s_om_铁硫化合物_分散", "s_sn球", "s_镍合金", "s_qzl_sem_wo3_颗粒"]
TEM = ["TEM_分散均匀球形颗粒", "TEM_严重团聚颗粒", "TEM_超细团聚载体颗粒", "TEM_团聚载体颗粒", "TEM_分散低信噪比球形小颗粒", "TEM_重叠清晰球形颗粒"]
aigc = ["aigc_ebsd", "aigc_磁性材料"]
app = ["app_分散水滴", "app_光斑", "app_催化剂", "app_截面", "app_others", "app_颗粒", "app_光镜"]
other = ["铜网", "磷酸铁锂_二次电子_截面", "均匀球形", "正极_一次颗粒_片状", "合金_硬质合金截面", "纳米金刚石",
         "正极_团聚_不规则_大颗粒", "正极_类球形", "负极_石墨_层状", "ebsd_晶粒", "花粉粒", "单根纳米管",
         "椭球_团聚", "正极_单晶_堆叠颗粒", "多边形", "规则排列均匀颗粒", "不均匀球形", "正极_单晶颗粒",
         "小颗粒附着", "片状", "铺展_长方形", "雄蕊细胞", "交叉纤维管", "分子筛_立方体", "磷酸铁锂_背散射",
         "负极_石墨_球状", "纳米颗粒_多面体", "负极_均一锂", "负极_石墨", "正极_一次颗粒_颗粒形", "负极_石墨_截面",
         "锥体", "黑洞", "堆叠_孔洞", "负极_锂枝晶", "分子筛", "孔隙", "交叉纳米线", "隔膜_孔隙", "颗粒覆盖", "长方体",
         "负极_金属锂小球", "铺展_二维晶粒", "合金_堆叠均匀球形颗粒", "催化剂_微通道", "硅藻壳", "正极_一次颗粒_条形",
         "多层截面", "疏松球状颗粒", "磷酸铁锂_背散射_截面", "正极_钴酸锂_截面", "正极_团聚_类球形颗粒", "铺展_立体晶粒",
         "堆叠条形", "磷酸铁锂_二次电子", "正极_极片_截面", "正极_团聚_不规则_小颗粒"]
black_scene_list = []

ScenarioSubset = {
    "public": public,
    "scenario": scenario,
    "TEM": TEM,
    "aigc": aigc,
    "app": app,
    "other": other,
    "blacklist": black_scene_list
}

"""deprecated
# 常规颗粒
particle_l1 = ['pubdt_emps', '不均匀球形', '多边形', '合金_堆叠均匀球形颗粒', '堆叠_孔洞', '平铺_规则排列', '平铺_平面', '均匀球形', '椭球_团聚', '细胞荧光染色', '正极_单晶颗粒',
               '正极_类球形', 'pubdt_cellpose_其他', 'pubdt_cellpose_cell_image', 'pubdt_dynamic_nuclear', 'pubdt_TiO2_sem', 'pubdt_TiO2_tem','sn球']  # 17

# 立体颗粒，堆叠颗粒
particle_l2 = ['分散黑色颗粒', '分子筛_立方体', '负极_均一锂', '负极_石墨_层状', '负极_石墨_球状', '合金_硬质合金截面', '纳米金刚石', '纳米颗粒_多面体', '片状',
               '平铺_管道', '平铺_立体', '疏松球状颗粒', '长方体', '正极_单晶_堆叠颗粒', '正极_钴酸锂_截面', '正极_团聚_类球形颗粒', '锥体', 'FexSy_多边形','颗粒覆盖', '分子筛', '负极_石墨_截面'] 

# 高密集颗粒
particle_l3 = ['磷酸铁锂_背散射', '磷酸铁锂_二次电子', '磷酸铁锂_二次电子_截面', '小颗粒附着', '磷酸铁锂_背散射_截面']

# 不规则晶粒平铺
particle_l4 = ['合金晶粒_铝材', '合金晶粒_铝材_纹理', '正极_极片_截面', '催化剂_微通道', '磁性材料', '负极_石墨', '负极_金属锂小球','镍合金', 'ebsd_晶粒']

# 一次颗粒
particle_l5 = ['正极_团聚_不规则_大颗粒', '正极_团聚_不规则_小颗粒', '正极_一次颗粒_颗粒形', '正极_一次颗粒_条形', '正极_一次颗粒_片状', '负极_锂枝晶']

# 条形
particle_l6 = ['单个纳米碳管', '堆叠条形', '粗管']

#催化剂
particle_l7 = ['催化剂_分散小颗粒', '催化剂_边界清楚重叠颗粒', '催化剂_分散圆形颗粒', '催化剂_小颗粒', '催化剂_大颗粒']

# 无数据，正在标注
particle_l8 = ['pubdt_LPBF', 'pubdt_nps', '不清晰球形颗粒', '平铺_长方形', '硅藻壳', '花粉粒', '铜网', '隔膜_孔隙', '雄蕊细胞', '黑洞']

# 无标注
particle_l9 = ['app_others',
               'app_催化剂',
               'app_光斑',
               'app_光镜',
               'app_分散水滴',
               'app_截面',
               'app_颗粒',
               'pubdt_NFFA-EUROPE_MEMS_devices_and_electrodes',
               'pubdt_NFFA-EUROPE_biological',
               'pubdt_NFFA-EUROPE_entangled_nanowires',
               'pubdt_NFFA-EUROPE_fibres',
               'pubdt_NFFA-EUROPE_nanowires_few',
               'pubdt_NFFA-EUROPE_other_film',
               'pubdt_NFFA-EUROPE_particles_dispersed',
               'pubdt_NFFA-EUROPE_particle_film',
               'pubdt_NFFA-EUROPE_particles_individal_NP',
               'pubdt_NFFA-EUROPE_particles_other_shape',
               'pubdt_NFFA-EUROPE_particles_small_clusters',
               'pubdt_NFFA-EUROPE_patterned_surface_3d_edge_patterned',
               'pubdt_NFFA-EUROPE_patterned_surface_3d_line',
               'pubdt_NFFA-EUROPE_patterned_surface_array',
               'pubdt_NFFA-EUROPE_patterned_surface_line_array',
               'pubdt_NFFA-EUROPE_patterned_surface_rings_spiral',
               'pubdt_NFFA-EUROPE_pillar',
               'pubdt_NFFA-EUROPE_porous_sponge',
               'pubdt_NFFA-EUROPE_powder_zoomin',
               'pubdt_NFFA-EUROPE_powder_zoomout',
               'pubdt_NFFA-EUROPE_smooth_film',
               'pubdt_NFFA-EUROPE_tips',
               'pubdt_NFFA-EUROPE_triangular_pillar',
               'qzl_sem_wo3',
               'qzl_sem_wo3_500x',
               'qzl_sem_wo3_颗粒',
               'qzl_sem_y2o3',
               'qzl_tem_wo3']

black_scene_list = ['pubdt_nanowire-seg', '负极_纤维杂质', '纳米线_针型', '纤维管', 'pubdt_bacteria', '多层截面', '碳管', 'pubdt_omnipose_bact', 'pubdt_omnipose_worm']

ScenarioSubset = {
    "L1": particle_l1,
    "L2": particle_l2,
    "L3": particle_l3,
    "L4": particle_l4,
    "L5": particle_l5,
    "L6": particle_l6,
    "L7": particle_l7,
    "L8": particle_l8,
    "L9": particle_l9,
    "blacklist": black_scene_list
}
"""