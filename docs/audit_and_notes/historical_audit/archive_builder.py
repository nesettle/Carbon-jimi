from pathlib import Path
import shutil

root = Path(r"C:\Users\lbwnb\Documents\Codex\2026-12-01\zi")
archive = root / "outputs" / "her_work_archive_20261210"
if archive.exists():
    shutil.rmtree(archive)
for name in ["01_主项目", "02_论文稿与配图", "03_工作笔记与审计", "04_外部材料", "05_24金属扩展"]:
    (archive / name).mkdir(parents=True, exist_ok=True)

def ignore(_dir, names):
    return [n for n in names if n == ".pytest_cache" or n.startswith("~$")]

def copy_tree(src, dst):
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)

copy_tree(Path(r"C:\Users\lbwnb\Documents\Codex\2026-11-10\zhe\outputs\her_integration_7890_20261112"), archive / "01_主项目" / "her_integration_7890_20261112")
copy_tree(root / "outputs" / "manuscript", archive / "02_论文稿与配图" / "manuscript")
copy_tree(root / "work", archive / "03_工作笔记与审计" / "work")
copy_tree(Path(r"C:\Users\lbwnb\Documents\Codex\2026-11-10\zhe\outputs\her_integration_7890_24metals_20261124"), archive / "05_24金属扩展" / "her_integration_7890_24metals_20261124")

external = {
    r"C:\Users\lbwnb\Desktop\全屏显示2（16比9）254mmx142.8mm_已补全(1).pptx": "组会PPT_全屏显示2（16比9）254mmx142.8mm_已补全(1).pptx",
    r"C:\Users\lbwnb\Desktop\10月文献\carbon-supported-high-entropy-electrocatalyst-des.pdf": "参考论文_carbon-supported-high-entropy-electrocatalyst-des.pdf",
    r"C:\Users\lbwnb\Downloads\opus_pkg\原始附件\cs6c00635_si_001.pdf": "参考论文补充材料_cs6c00635_si_001.pdf",
    r"C:\Users\lbwnb\Downloads\opus_pkg\原始附件\元素分析数据表.xlsx": "原始数据_元素分析数据表.xlsx",
    r"C:\Users\lbwnb\Desktop\oct work\1.2w文献处理\WoS_合并_12000条.xlsx": "WoS来源_WoS_合并_12000条.xlsx",
    str(root / "work" / "manuscript" / "ppt_text.txt"): "PPT文本提取稿.txt",
    str(root / "work" / "manuscript" / "reference.txt"): "参考论文文本提取稿.txt",
}
for src, name in external.items():
    srcp = Path(src)
    if srcp.exists():
        shutil.copy2(srcp, archive / "04_外部材料" / name)
    else:
        print(f"MISSING {src}")
print(archive)
