from pathlib import Path
import pandas as pd
from .benchmark import ScenarioEvaluator

# SCENARIO EVALUATION


def scenario_evaluation(
    scenario_list,
    identifier,
    pred_masks=None,
    pred_json=None,
    extractor_model=None,
    root_dir='/instrument/micro_img/projects/uniaims/data/dvc_data/scenario',
    gt_dir = '',
    out_dir="/instrument/micro_img/projects/uniaims/result",
    datastat_file='',
    sub_dir="benchmark",
    compared_identifier="",
    csv_identifier=""
):
    """
    scenario_list: the list of scenario to be evaluated
    identifier: the identifier name of this evalution
    pred_masks: predict masks in memory, format: {"scenario_name/img_path":mask}
    pred_json: predict result
    extractor_model: specified it if want to evalution online
    root_dir: the root dir of scenario to be evaluated
    out_dir: the output dir
    datastat_file: specified it if you want to add data s info in the result
    sub_dir: "benchmark" or "label"
    compared_identifier: specified it if want to compared with other evalution

    NOTE: you can evaluate by specified one of the three parameters: pred_masks/pred_json/extractor_model
    """

    byScene_path = f"{out_dir}/{sub_dir}/{identifier}/stats_{identifier}{csv_identifier}_byScene.csv"
    bySample_path = f"{out_dir}/{sub_dir}/{identifier}/stats_{identifier}{csv_identifier}_bySample.csv"

    if (not Path(byScene_path).exists()) or (not Path(bySample_path).exists()):
        out_csv_path = f"{out_dir}/{sub_dir}/{identifier}/stats_{identifier}{csv_identifier}.csv"
        out_vis_path = f"{out_dir}/{sub_dir}/{identifier}/visualize"
        evaluator = ScenarioEvaluator(root_dir, gt_dir=gt_dir, scenario_list=scenario_list, sub_dir=sub_dir)
        if extractor_model is None:
            evaluator.StarDistAP_eval_offline(pred_masks=pred_masks, pred_json=pred_json,
                                              out_csv_path=out_csv_path, out_vis_path=out_vis_path)
        else:
            evaluator.StarDistAP_eval_online(extractor_model, out_csv_path=out_csv_path, out_vis_path=out_vis_path)
        # add datastat
        if datastat_file != "":
            df = pd.read_csv(byScene_path)
            data_df = pd.read_csv(datastat_file)
            data_df.drop(columns=["raw_image", "to_be_labeled", "labeling",
                                  "label_delta", "benchmark_delta"], inplace=True, errors="ignore")
            merged_df = pd.merge(df, data_df, on="scenario", how="left", suffixes=("", ""))
            merged_df["label"] = merged_df["label"].fillna(0).astype(int)
            merged_df["benchmark"] = merged_df["benchmark"].fillna(0).astype(int)
            merged_df.to_csv(
                byScene_path,
                index=False, encoding="utf-8"
            )

    if compared_identifier != "":
        print("start to generate compared data!")
        if Path(f"{out_dir}/{sub_dir}/{compared_identifier}/stats_{compared_identifier}_byScene.csv").exists():
            df = pd.read_csv(byScene_path)
            df = df[df['scenario'] != "average"]
            compared_result = Path(
                f"{out_dir}/{sub_dir}/{compared_identifier}/stats_{compared_identifier}_byScene.csv")
            compared_df = pd.read_csv(compared_result)
            merged_df = pd.merge(df, compared_df, on="scenario", how="left", suffixes=("", "_compared"))
            merged_df["ap@0.5_delta"] = (
                merged_df["ap@0.5"] - merged_df["ap@0.5_compared"])
            merged_df["label_delta"] = (merged_df["label"] - merged_df["label_compared"]).fillna(0)
            merged_df["benchmark_delta"] = (
                merged_df["benchmark"] - merged_df["benchmark_compared"]).fillna(0)
            ap_fields = ["ap@0.5", "ap@0.5_compared", "ap@0.5_delta"]
            cnt_fields = ["label", "benchmark", "label_compared",
                          "benchmark_compared", "label_delta", "benchmark_delta"]
            merged_df = merged_df[["scenario"] + ap_fields + cnt_fields]

            merged_df[cnt_fields] = merged_df[cnt_fields].fillna(0).astype(int)

            sum_values = merged_df[cnt_fields].sum().fillna(0).astype(int)
            mean_values = merged_df[ap_fields].mean()
            summary_row = pd.concat([sum_values, mean_values], axis=0)
            summary_row["scenario"] = "summary"
            merged_df.loc['summary'] = summary_row
            merged_df.to_csv(
                f"{out_dir}/{sub_dir}/{identifier}/compared_{identifier}-vs-{compared_identifier}_byScene.csv",
                index=False, encoding="utf-8"
            )
        else:
            print(f"compared_identifier csv not found: stats_{compared_identifier}_byScene.csv")

        if Path(f"{out_dir}/{sub_dir}/{compared_identifier}/stats_{compared_identifier}_bySample.csv").exists():
            df = pd.read_csv(bySample_path)
            compared_result = Path(
                f"{out_dir}/{sub_dir}/{compared_identifier}/stats_{compared_identifier}_bySample.csv")
            compared_df = pd.read_csv(compared_result)
            merged_df = pd.merge(df, compared_df, on=["name"], how="left", suffixes=("", "_compared"))
            merged_df["ap@0.5_delta"] = (
                merged_df["ap@0.5"] - merged_df["ap@0.5_compared"]).fillna(0)
            fields = ["name", "scenario", "ap@0.5", "ap@0.5_compared", "ap@0.5_delta",
                      "tp@0.5", "fp@0.5", "fn@0.5", "tp@0.5_compared", "fp@0.5_compared", "fn@0.5_compared"]
            merged_df = merged_df[fields]
            merged_df.to_csv(
                f"{out_dir}/{sub_dir}/{identifier}/compared_{identifier}-vs-{compared_identifier}_bySample.csv",
                index=False, encoding="utf-8", float_format="%.4f"
            )
        else:
            print(f"compared_identifier csv not found: stats_{compared_identifier}_bySample.csv")
