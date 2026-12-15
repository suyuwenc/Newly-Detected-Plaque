import logging
import os
import threading
import traceback
from glob import glob

import numpy as np
import pandas as pd
import SimpleITK as sitk
import tqdm
from radiomics import featureextractor

logging.getLogger('radiomics').setLevel(logging.ERROR)

base_dir = "data/fai"


def get_radiomics():

    case_nums = os.listdir(base_dir)

    num_threads = 8
    threads = []
    interval = len(case_nums) // num_threads
    for i in range(num_threads):
        if i == num_threads - 1:
            sub_case_nums = case_nums[i*interval: ]
        else:
            sub_case_nums = case_nums[i*interval: (i+1)*interval]

        t = threading.Thread(target=get_radiomics_single, args=(base_dir, sub_case_nums))
        t.start()
        threads.append(t)

    # Wait for all case workbooks before merging.
    for t in threads:
        t.join()


def get_radiomics_single(base_dir, sub_case_nums):

    for case_num in tqdm.tqdm(sub_case_nums):
        total_fai = []
        total_vessel = []

        case_dir = os.path.join(base_dir, case_num)
        save_path = os.path.join(case_dir, f"{case_num}.xlsx")
        if os.path.exists(save_path):
            continue

        try:
            sec_dir = os.path.join(case_dir, "fai/section")
            for img_name in os.listdir(sec_dir):
                try:
                    if "img" not in img_name or img_name.startswith("."):
                        continue
                    # Match each segment image with its mask.
                    print(f"Extracting features for case {case_num} from {img_name}")
                    fai_name = img_name.replace("img", "fai")
                    img_path = os.path.join(sec_dir, img_name)
                    fai_path = os.path.join(sec_dir, fai_name)

                    img = sitk.ReadImage(img_path)
                    mask = sitk.ReadImage(fai_path)
                    # Split the mask into PCAT and vessel regions.
                    mask_arr = sitk.GetArrayFromImage(mask)
                    fai_arr = (mask_arr==1).astype(np.uint8)
                    vessel_arr = (mask_arr==2).astype(np.uint8)

                    fai = sitk.GetImageFromArray(fai_arr)
                    fai.CopyInformation(img)
                    vessel = sitk.GetImageFromArray(vessel_arr)
                    vessel.CopyInformation(img)

                    # Extract all PCAT features.
                    fai_extractor = featureextractor.RadiomicsFeatureExtractor()
                    fai_extractor.enableImageTypeByName('LoG')
                    fai_extractor.enableImageTypeByName('Wavelet')
                    fai_extractor.enableAllFeatures()
                    fai_features = fai_extractor.execute(img, fai)
                    fai_features["case_num"] = case_num
                    fai_features["sec_name"] = img_name
                    total_fai.append(fai_features)

                    # Extract all vessel features.
                    vessel_extractor = featureextractor.RadiomicsFeatureExtractor()
                    vessel_extractor.enableImageTypeByName('LoG')
                    vessel_extractor.enableImageTypeByName('Wavelet')
                    vessel_extractor.enableAllFeatures()
                    vessel_features = vessel_extractor.execute(img, vessel)
                    vessel_features["case_num"] = case_num
                    vessel_features["sec_name"] = img_name.split(".")[0]
                    total_vessel.append(vessel_features)

                except Exception:
                    traceback.print_exc()
                    continue

            # Save both sheets in one workbook per case.
            with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                fai_df = pd.DataFrame(total_fai)
                fai_df.to_excel(writer, sheet_name='fai', index=False)
                vessel_df = pd.DataFrame(total_vessel)
                vessel_df.to_excel(writer, sheet_name='vessel', index=False)

        except Exception:
            traceback.print_exc()
            continue


def extract_prefix(s):
    s = str(s)
    return s.split('.')[0] if '.' in s else s


def merge_features():

    input_folder = base_dir
    output_file = "data/summary.xlsx"
    target_keywords = ['pLAD']

    # Read the case workbooks.
    all_files = glob(os.path.join(input_folder, '*', '*.xlsx'))
    all_rows = []
    all_col_names = []

    for file in all_files:
        print(f'Processing {file}')
        row_values_total = []
        col_names_total = []
        case_num = None

        for sheet_name in ['fai', 'vessel']:
            try:
                df = pd.read_excel(file, sheet_name=sheet_name, dtype={'case_num': str})
                if df.empty:
                    print(f"Skipping the empty {sheet_name} sheet.")
                    continue
            except Exception as e:
                print(f"Skipping the {sheet_name} sheet because it could not be read ({e}).")
                continue

            name_col = df.columns[-1]
            case_num_col = df.columns[-2]

            # Keep the pLAD rows in each sheet.
            df_filtered = df[df[name_col].astype(str).str.contains('|'.join(target_keywords))]
            if df_filtered.empty:
                print(f"No pLAD rows found in the {sheet_name} sheet.")
                continue

            # Read the case number once.
            if case_num is None:
                case_num = df_filtered[case_num_col].iloc[0]

            # Start at column 10 and omit case_num and sec_name.
            data_block = df_filtered.iloc[:, 9:-2]
            name_prefixes = df_filtered[name_col].apply(extract_prefix)

            for i, prefix in enumerate(name_prefixes):
                row_values = data_block.iloc[i].values
                row_cols = data_block.columns
                col_names_total.extend([f"{sheet_name}_{prefix}_{col}" for col in row_cols])
                row_values_total.extend(row_values)

        # Combine both regions in one row per case.
        if case_num is not None:
            all_rows.append([case_num] + row_values_total)
            if not all_col_names:  # Use the first case for the column names.
                all_col_names = ['case_num'] + col_names_total

    # Save the combined pLAD table.
    result_df = pd.DataFrame(all_rows, columns=all_col_names)
    result_df.to_excel(output_file, index=False)
    print(f"Saved the summary to {output_file}")

    # Export separate PCAT and vessel tables for modeling.
    fai_cols = ['case_num']
    vessel_cols = ['case_num']

    for col in result_df.columns:
        if col.startswith('fai_pLAD_original_') or col.startswith('fai_pLAD_wavelet-'):
            fai_cols.append(col)

        if col.startswith('vessel_pLAD_original_shape_'):
            continue
        if col.startswith('vessel_pLAD_original_') or col.startswith('vessel_pLAD_wavelet-'):
            vessel_cols.append(col)

    fai_df = result_df[fai_cols]
    vessel_df = result_df[vessel_cols]

    fai_path = 'data/pLAD_fai_extracted.xlsx'
    vessel_path = 'data/pLAD_vessel_extracted.xlsx'
    options = {'default_format_properties': {'font_name': 'DengXian', 'font_scheme': 'none'}}
    for path, df in [(fai_path, fai_df), (vessel_path, vessel_df)]:
        with pd.ExcelWriter(path, engine='xlsxwriter', engine_kwargs={'options': options}) as writer:
            df.to_excel(writer, index=False)


if __name__ == "__main__":
    get_radiomics()
    merge_features()
