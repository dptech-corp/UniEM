import glob
import os
from pathlib import Path


def list_files(base_dir, extensions=None):
    files = []
    for root, ds, fs in os.walk(base_dir):
        for f in fs:
            if extensions is None or f.endswith(tuple(extensions)):
                fullname = os.path.join(root, f)
                files.append(fullname)
    return files


def get_file_list(input_string):
    file_list = []

    # 检查输入是否是文件路径
    if os.path.isfile(input_string):
        file_list.append(input_string)
    elif os.path.isdir(input_string):
        # 如果是目录，递归地获取目录下的所有文件
        for root, dirs, files in os.walk(input_string):
            for file in files:
                file_list.append(os.path.join(root, file))
    else:
        # 如果输入是文件模式（如使用glob模式），则直接使用glob获取文件列表
        file_list = glob.glob(input_string)

    return file_list


def get_file_extension(file_name):
    return file_name.split(".")[-1].lower()


def get_filename(file_path):
    return os.path.basename(file_path)


def get_filename_without_extension(file_path):
    return Path(file_path).stem


def get_dir(file_path):
    return os.path.dirname(file_path)


def is_relative_path(path):
    # Windows系统中的绝对路径判断
    if path.startswith("\\") or path.startswith("/") or path.startswith("\\\\"):
        return False
    # 检查是否有盘符，如C:\
    if len(path) > 1 and path[1] == ":":
        return False
    # Unix-like系统中的绝对路径判断
    if path.startswith("/"):
        return False
    return True
