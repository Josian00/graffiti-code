import PIL
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # Disable PIL's image size warning

def compress_image(input_path, output_path, quality=85):
    """
    Compress an image and save it to a new file.

    Parameters:
    - input_path: str, path to the input image file.
    - output_path: str, path where the compressed image will be saved.
    - quality: int, quality of the output image (1-100).
    """
    try:
        with Image.open(input_path) as img:
            img.save(output_path, format='JPEG', quality=quality, optimize=True)
            print(f"Image saved to {output_path} with quality={quality}.")
    except Exception as e:
        print(f"Error compressing image: {e}")

def resize_image(input_path, output_path, size=(224, 224)):
    """
    Resize an image to a specified size and save it to a new file.

    Parameters:
    - input_path: str, path to the input image file.
    - output_path: str, path where the resized image will be saved.
    - size: tuple, new size for the image (width, height).
    """
    try:
        with Image.open(input_path) as img:
            img = img.resize(size)
            img.save(output_path)
            print(f"Image resized and saved to {output_path}.")
    except Exception as e:
        print(f"Error resizing image: {e}")


resize_image("F:/output/brother_dcpj715w_normal_photo_2.jpg", "LaTeX1/figures/datensatz-1-beispiel.jpg", size=(10200, 14031))
#resize_image("Grad-CAM2_wrong.png", "Grad-CAM2_wrong_resized.jpg", size=(10200, 14031))

compress_image("LaTeX1/figures/datensatz-1-beispiel.jpg", "LaTeX1/figures/datensatz-1-beispiel.jpg", quality=85)
#compress_image("Grad-CAM2_wrong_resized.jpg", "Grad-CAM2_wrong_rezised_compressed.jpg", quality=85)