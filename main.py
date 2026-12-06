import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Which model to score with:
#   "swint"    -> Swin attention  (class_density_metric.py)
#   "convnext" -> ConvNeXt Grad-CAM, batched/faster  (class_density_metric_convnext.py)
MODEL = "convnext"

if MODEL == "convnext":
    import class_density_metric_convnext as cdm
else:
    import class_density_metric as cdm


IMAGE_PATH = r"F:\\PaperDataset+\\Offset-Elektrophoto_04.tif"
#IMAGE_PATH = cdm.LARGE_IMAGE_PATH

if __name__ == "__main__":
    results = cdm.run_on_image(IMAGE_PATH)
    print(f"Done: {len(results)} crop(s) -> {cdm.OUTPUT_DIR}/class_density.csv")
