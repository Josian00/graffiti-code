import torch
import io
import sys
import torchvision.transforms as transforms
from create_newdataset import LazyMultiLabelCropDataset, LazyCropDataset
from init_models import model_zoo
from dataclasses import dataclass
from typing import List, Tuple
from queue import Queue
import PySimpleGUI as sg
import threading
from PIL import Image


# Default parameters for Evaluation
DEFAULT_CLASSIFY_PARAMS = {
    'model_name': 'swint',
    'NUM_CLASSES': 4,
    'model_state_dict_path': 'models_paper/swint_best_paper_test1_corrected.pth',
    'dataset_path': 'F:/paper_crops_30_validation_corrected/labels.csv',
    'class_names': 'Dry-Toner,Liquid-Toner,Offset,Inkjet',
    'multilabel': True,
    'IMG_SIZE': 224,
    'image_number': 1,
}

# Small helper to convert PIL image to PNG bytes for PySimpleGUI Image element
def pil_to_bytes(img: Image.Image, maxsize: Tuple[int,int]=None):
    if maxsize:
        img = img.copy()
        img.thumbnail(maxsize)
    bio = io.BytesIO()
    img.save(bio, format="PNG")
    return bio.getvalue()

# File-like writer that pushes text to a queue
class QueueWriter:
    def __init__(self, queue: Queue):
        self.queue = queue
    def write(self, text):
        if text:
            self.queue.put(('text', text))
    def flush(self):
        pass

class CropDatasetWithPath(LazyMultiLabelCropDataset):
    def __getitem__(self, idx):
        image, target = super().__getitem__(idx)

        img_path = self.df.iloc[idx, 0]
        return image, target, img_path


@dataclass
class EvalConfig:
    model_name: str = 'convnext_tiny'
    NUM_CLASSES: int = 4
    model_state_dict_path: str = 'models_paper/convnext_tiny_best_paper_test2_corrected.pth'
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_path: str = 'F:/paper_crops_30_validation_corrected/labels.csv'
    image_number: int = 1
    class_names: List[str] = None
    multilabel: bool = True
    IMG_SIZE: int = 224
    show_crop: bool = True
    max_preview_size: Tuple[int,int] = (512, 512)


    def __post_init__(self):
        if self.class_names is None:
            self.class_names = ['Dry-Toner', 'Liquid-Toner', 'Offset', 'Inkjet']

def classify(cfg: EvalConfig, queue: Queue, stop_event: threading.Event):
    old_stdout = sys.stdout
    sys.stdout = QueueWriter(queue)
    try:
        queue.put(('text', "Classifying Crop\n"))
        device = cfg.device

        try:
            model = model_zoo[cfg.model_name](device, cfg.NUM_CLASSES)
            model.load_state_dict(torch.load(cfg.model_state_dict_path, weights_only=True))
        except Exception as e:
            queue.put(('text', f"Error initializing model {cfg.model_name}: {e}\n"))
            return
        model.eval()

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225]),
            transforms.Resize((224,224), transforms.InterpolationMode.BILINEAR, antialias=False)
        ])

        if cfg.multilabel:
            dataset = CropDatasetWithPath(csv_file=cfg.dataset_path, transform=transform_test)
        else:
            dataset = LazyCropDataset(csv_file=cfg.dataset_path, transform=transform_test)

        queue.put(('text', "Starting model classification on crop ...\n"))
        if cfg.multilabel:
            with torch.no_grad():
                crop, target, img_path = dataset.__getitem__(cfg.image_number)
                crop = crop.to(device).unsqueeze(0)
                target = target.to(device).float()

                y = model(crop)
                probs = torch.sigmoid(y)
                pred_labels = (probs > 0.5).int()

                prediction = pred_labels.cpu().numpy()
                probability = probs.cpu().numpy()
                target = target.cpu().numpy()
            
        else:
            with torch.no_grad():
                crop, target = dataset.__getitem__(cfg.image_number)
                crop = crop.to(device).unsqueeze(0)
                target = target.to(device).float()

                y = model(crop)
                probs = torch.nn.functional.softmax(y, dim=1)
                pred_labels = y.argmax(1).int()

                pred_onehot = torch.nn.functional.one_hot(pred_labels, num_classes=cfg.NUM_CLASSES)

                targets_onehot = torch.nn.functional.one_hot(target.long(), num_classes=cfg.NUM_CLASSES)

                prob_onehot = torch.nn.functional.one_hot(probs.long(), num_classes=cfg.NUM_CLASSES)

                prediction = pred_onehot.cpu().numpy()
                probability = prob_onehot.onehot.cpu().numpy()
                target = targets_onehot.cpu().numpy()

        invTrans = transforms.Compose([ transforms.Normalize(mean = [ 0., 0., 0. ],
                                                     std = [ 1/0.229, 1/0.224, 1/0.225 ]),
                                transforms.Normalize(mean = [ -0.485, -0.456, -0.406 ],
                                                     std = [ 1., 1., 1. ]),
                               ])

        inv_tensor = invTrans(crop.squeeze())
        
        preview = transforms.ToPILImage()(inv_tensor)
        queue.put(('image', pil_to_bytes(preview, cfg.max_preview_size)))
        queue.put(('text', f"Preview image Path: {img_path}\n"))

        queue.put(('text', f"Target: {target}, Prediction: {prediction}, Confidence: {probability}\n"))
        queue.put(('done', None))

    finally:
        sys.stdout = old_stdout


def build_window(default_cfg: EvalConfig):
    sg.theme('DarkBlue2')
    left_col = [
        [sg.Text('Model Name:', size=(20, 1)), 
         sg.Combo(['resnet50', 'resnet18', 'googlenet', 'mobilenet_v3', 'squeezenet', 
                   'alexnet', 'convnext_tiny', 'vit', 'deepten', 
                   'efficientnet', 'swint', 'deit', 'dino'], 
                  default_value=DEFAULT_CLASSIFY_PARAMS['model_name'], key='eval_model_name', size=(27, 1))],
        
        [sg.Text('Number of Classes:', size=(20, 1)), 
         sg.InputText(DEFAULT_CLASSIFY_PARAMS['NUM_CLASSES'], key='eval_NUM_CLASSES', size=(30, 1))],
        
        [sg.Text('Image Size (IMG_SIZE):', size=(20, 1)), 
         sg.InputText(DEFAULT_CLASSIFY_PARAMS['IMG_SIZE'], key='eval_IMG_SIZE', size=(30, 1))],
        
        [sg.Text('_' * 80)],
        
        [sg.Text('Model State Dict Path:', size=(20, 1)), 
         sg.InputText(DEFAULT_CLASSIFY_PARAMS['model_state_dict_path'], key='eval_model_state_dict_path', size=(30, 1)),
         sg.FileBrowse()],
        
        [sg.Text('Dataset CSV Path:', size=(20, 1)), 
         sg.InputText(DEFAULT_CLASSIFY_PARAMS['dataset_path'], key='eval_dataset_path', size=(30, 1)),
         sg.FileBrowse()],

        [sg.Text('Image Index:', size=(20, 1)),
         sg.InputText(DEFAULT_CLASSIFY_PARAMS['image_number'], key='eval_image_number', size=(30, 1))],
        
        [sg.Text('_' * 80)],
        
        [sg.Text('Class Names (comma-separated):', size=(20, 1))],
        [sg.InputText(DEFAULT_CLASSIFY_PARAMS['class_names'], key='eval_class_names', size=(62, 1))],
        
        [sg.Text('_' * 80)],
        
        [sg.Checkbox('Multilabel Classification', default=DEFAULT_CLASSIFY_PARAMS['multilabel'], key='eval_multilabel')],
        [sg.Button('Run', key='run'), sg.Button('Stop', key='stop'), sg.Button('Reset', key='reset'), sg.Button('Exit')]
    ]

    right_col = [
        [sg.Text('Live Preview')],
        [sg.Image(key='preview', size=default_cfg.max_preview_size)],
    
        [sg.Text('_'*80)],
        [sg.Text('Console Output')],
        [sg.Multiline(size=(80,20), key='console', autoscroll=True, disabled=True)]
    ]

    layout = [[sg.Column(left_col), sg.VSeperator(), sg.Column(right_col)]]
    return sg.Window('Classify Crop - GUI', layout, finalize=True)

def main():
    default_cfg = EvalConfig()
    window = build_window(default_cfg)
    q = Queue()
    worker_thread = None
    stop_event = threading.Event()

    while True:
        try:
            while not q.empty():
                typ, val = q.get_nowait()
                if typ == 'text':
                    window['console'].update(val, append=True)
                elif typ == 'image':
                    window['preview'].update(data=val)
                elif typ == 'done':
                    window['console'].update('\n=== WORKER FINISHED ===\n', append=True)
                    worker_thread = None
        except Exception as e:
            window['console'].update(f"{e}")
            pass

        event, values = window.read(timeout=100)
        if event == sg.WIN_CLOSED or event == 'Exit':
            if worker_thread and worker_thread.is_alive():
                stop_event.set()
                worker_thread.join(timeout=2)
            break

        if event == 'reset':
            for key, value in DEFAULT_CLASSIFY_PARAMS.items():
                eval_key = f'eval_{key}'
                if eval_key in values:
                    window[eval_key].update(value)

        if event == 'run':
            if worker_thread and worker_thread.is_alive():
                window['console'].update('A process is already running.\n', append=True)
                continue

            cfg = EvalConfig(
                model_name= values['eval_model_name'],
                NUM_CLASSES= int(values['eval_NUM_CLASSES']),
                model_state_dict_path= values['eval_model_state_dict_path'],
                dataset_path= values['eval_dataset_path'],
                image_number= int(values['eval_image_number']),
                class_names= values['eval_class_names'],
                multilabel= values['eval_multilabel'],
                IMG_SIZE= int(values['eval_IMG_SIZE']),
            )
            stop_event.clear()
            worker_thread = threading.Thread(target=classify, args=(cfg, q, stop_event), daemon=True)
            worker_thread.start()
            window['console'].update('Started worker\n', append=True)

        if event == 'stop':
            if worker_thread and worker_thread.is_alive():
                stop_event.set()
                window['console'].update('Stop signal sent\n', append=True)

    window.close()



if __name__ == '__main__':
    main()