from network_test import main, Config
from torch.utils.tensorboard import SummaryWriter
import torch
import torchmetrics
import torchmetrics.classification
import PySimpleGUI as sg
import sys
import io
import traceback
import threading
from queue import Queue
from contextlib import redirect_stdout, redirect_stderr


class QueueWriter:
    """A file-like object that writes to a queue for real-time GUI updates"""
    def __init__(self, queue):
        self.queue = queue
    
    def write(self, text):
        if text:
            self.queue.put(text)
        return len(text)
    
    def flush(self):
        pass
    
    def isatty(self):
        return False

# Default parameters for Training
DEFAULT_TRAINING_PARAMS = {
    'learning_rate': 1e-4,
    'batch_size': 16,
    'log_dir': 'paper/EfficientNet/paper+_100-30-30_final',
    'NUM_CLASSES': 4,
    'epochs': 9999,
    'patience': 15,
    'weights': True,
    'multilabel': True,
    'model_name': 'efficientnet',
    'model_save_path': 'models_paper/efficientnet_paper+_100-30-30_final.pth',
    'model_state_dict_save_path': 'models_paper/efficientnet_best_paper+_100-30-30_final.pth',
    'dataset_csv_path': 'F:/paper+_crops_100_final/labels.csv',
    # Early stopping selects on validation; test stays untouched until evaluation.
    'val_dataset_csv_path': 'F:/paper+_crops_50_validation_final/labels.csv',
    'test_dataset_csv_path': 'F:/paper+_crops_30-test_final/labels.csv',
}

# Default parameters for Evaluation
DEFAULT_EVAL_PARAMS = {
    'model_name': 'swint',
    'NUM_CLASSES': 4,
    'model_state_dict_path': 'models_paper/swint_best_paper+_100-30-30_final.pth',
    'dataset_path': 'F:/paper+_crops_30-validation/labels.csv',
    'class_names': 'Dry-Toner,Liquid-Toner,Offset,Inkjet',
    'multilabel': True,
    'IMG_SIZE': 224,
    'BATCH_SIZE': 8,
}

def create_training_tab():
    """Create the Training configuration tab"""
    layout = [
        [sg.Text('Learning Rate:', size=(20, 1)), 
         sg.InputText(DEFAULT_TRAINING_PARAMS['learning_rate'], key='learning_rate', size=(30, 1))],
        
        [sg.Text('Batch Size:', size=(20, 1)), 
         sg.InputText(DEFAULT_TRAINING_PARAMS['batch_size'], key='batch_size', size=(30, 1))],
        
        [sg.Text('Number of Classes:', size=(20, 1)), 
         sg.InputText(DEFAULT_TRAINING_PARAMS['NUM_CLASSES'], key='NUM_CLASSES', size=(30, 1))],
        
        [sg.Text('Epochs:', size=(20, 1)), 
         sg.InputText(DEFAULT_TRAINING_PARAMS['epochs'], key='epochs', size=(30, 1))],

        [sg.Text('Patience:', size=(20,1)),
         sg.InputText(DEFAULT_TRAINING_PARAMS['patience'], key='patience', size=(30,1))],
        
        [sg.Text('Model Name:', size=(20, 1)), 
         sg.Combo(['resnet50', 'resnet18', 'googlenet', 'mobilenet_v3', 'squeezenet', 
                   'alexnet', 'convnext_tiny', 'swin_v2_t', 'vit', 'deepten', 
                   'efficientnet', 'swint', 'deit', 'dino'], 
                  default_value=DEFAULT_TRAINING_PARAMS['model_name'], key='model_name', size=(27, 1))],
        
        [sg.Text('_' * 80)],
        
        [sg.Text('TensorBoard Log Dir:', size=(20, 1)), 
         sg.InputText(DEFAULT_TRAINING_PARAMS['log_dir'], key='log_dir', size=(30, 1)),
         sg.FolderBrowse()],
        
        [sg.Text('Dataset CSV Path:', size=(20, 1)), 
         sg.InputText(DEFAULT_TRAINING_PARAMS['dataset_csv_path'], key='dataset_csv_path', size=(30, 1)),
         sg.FileBrowse()],
        
        [sg.Text('Validation Dataset CSV:', size=(20, 1)), 
         sg.InputText(DEFAULT_TRAINING_PARAMS['val_dataset_csv_path'], key='val_dataset_csv_path', size=(30, 1)),
         sg.FileBrowse()],
        
        [sg.Text('Model Save Path:', size=(20, 1)), 
         sg.InputText(DEFAULT_TRAINING_PARAMS['model_save_path'], key='model_save_path', size=(30, 1))],
        
        [sg.Text('Model State Dict Save Path:', size=(20, 1)), 
         sg.InputText(DEFAULT_TRAINING_PARAMS['model_state_dict_save_path'], key='model_state_dict_save_path', size=(30, 1))],
        
        [sg.Text('_' * 80)],
        
        [sg.Checkbox('Use Weights', default=DEFAULT_TRAINING_PARAMS['weights'], key='weights'),
         sg.Checkbox('Multilabel Classification', default=DEFAULT_TRAINING_PARAMS['multilabel'], key='multilabel')],
    ]
    return layout

def create_evaluation_tab():
    """Create the Evaluation configuration tab"""
    layout = [
        [sg.Text('Model Name:', size=(20, 1)), 
         sg.Combo(['resnet50', 'resnet18', 'googlenet', 'mobilenet_v3', 'squeezenet', 
                   'alexnet', 'convnext_tiny', 'vit', 'deepten', 
                   'efficientnet', 'swint', 'deit', 'dino'], 
                  default_value=DEFAULT_EVAL_PARAMS['model_name'], key='eval_model_name', size=(27, 1))],
        
        [sg.Text('Number of Classes:', size=(20, 1)), 
         sg.InputText(DEFAULT_EVAL_PARAMS['NUM_CLASSES'], key='eval_NUM_CLASSES', size=(30, 1))],
        
        [sg.Text('Image Size (IMG_SIZE):', size=(20, 1)), 
         sg.InputText(DEFAULT_EVAL_PARAMS['IMG_SIZE'], key='eval_IMG_SIZE', size=(30, 1))],
        
        [sg.Text('Batch Size:', size=(20, 1)), 
         sg.InputText(DEFAULT_EVAL_PARAMS['BATCH_SIZE'], key='eval_BATCH_SIZE', size=(30, 1))],
        
        [sg.Text('_' * 80)],
        
        [sg.Text('Model State Dict Path:', size=(20, 1)), 
         sg.InputText(DEFAULT_EVAL_PARAMS['model_state_dict_path'], key='eval_model_state_dict_path', size=(30, 1)),
         sg.FileBrowse()],
        
        [sg.Text('Dataset CSV Path:', size=(20, 1)), 
         sg.InputText(DEFAULT_EVAL_PARAMS['dataset_path'], key='eval_dataset_path', size=(30, 1)),
         sg.FileBrowse()],
        
        [sg.Text('_' * 80)],
        
        [sg.Text('Class Names (comma-separated):', size=(20, 1))],
        [sg.InputText(DEFAULT_EVAL_PARAMS['class_names'], key='eval_class_names', size=(62, 1))],
        
        [sg.Text('_' * 80)],
        
        [sg.Checkbox('Multilabel Classification', default=DEFAULT_EVAL_PARAMS['multilabel'], key='eval_multilabel')],
    ]
    return layout

def create_gui_layout():
    """Create the PySimpleGUI layout with tabs"""
    training_tab = [[sg.Column(create_training_tab())]]
    evaluation_tab = [[sg.Column(create_evaluation_tab())]]
    
    layout = [
        [sg.Text('Training & Evaluation Configuration', font=('Helvetica', 16, 'bold'))],
        [sg.Text('_' * 80)],
        [sg.TabGroup([
            [sg.Tab('Training', training_tab),
             sg.Tab('Evaluation', evaluation_tab)]
        ], key='tab_group')],
        [sg.Text('_' * 80)],
        [sg.Text('Output Log:', font=('Helvetica', 10, 'bold'))],
        [sg.Multiline(size=(80, 15), key='output_log', disabled=True)],
        
        [sg.Button('Run', size=(15, 1)), 
         sg.Button('Reset to Defaults', size=(15, 1)),
         sg.Button('Exit', size=(15, 1))],
    ]
    return layout

def run_training_with_params(params, output_queue):
    """Run the main training function with updated parameters (threaded)"""
    # Redirect stdout/stderr to queue writer for real-time output
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = QueueWriter(output_queue)
    sys.stderr = QueueWriter(output_queue)
    
    try:
        # Build Config and call network_test.main(cfg)
        cfg = Config(
            learning_rate=float(params['learning_rate']),
            batch_size=int(params['batch_size']),
            log_dir=params['log_dir'],
            NUM_CLASSES=int(params['NUM_CLASSES']),
            epochs=int(params['epochs']),
            patience=int(params['patience']),
            weights=bool(params['weights']),
            multilabel=bool(params['multilabel']),
            model_name=params['model_name'],
            model_save_path=params['model_save_path'],
            model_state_dict_save_path=params['model_state_dict_save_path'],
            dataset_csv_path=params['dataset_csv_path'],
            val_dataset_csv_path=params['val_dataset_csv_path'],
        )

        main(cfg)
        output_queue.put("\n\n=== TRAINING COMPLETED SUCCESSFULLY ===\n")
        output_queue.put(('done', None))
    
    except Exception as e:
        error_msg = f"\n\nERROR: {str(e)}\n\nTraceback:\n{traceback.format_exc()}\n"
        output_queue.put(error_msg)
        output_queue.put(('done', None))
    
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr

def run_evaluation_with_params(params, output_queue):
    """Run the evaluation function with updated parameters (threaded)"""
    # Redirect stdout/stderr to queue writer for real-time output
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = QueueWriter(output_queue)
    sys.stderr = QueueWriter(output_queue)
    
    try:
        # Import here to avoid circular imports
        from confusion_matrix_metrics import main as eval_main, EvalConfig
        
        # Parse class names
        class_names = [name.strip() for name in params['class_names'].split(',')]
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        cfg = EvalConfig(
            model_name=params['model_name'],
            NUM_CLASSES=int(params['NUM_CLASSES']),
            model_state_dict_path=params['model_state_dict_path'],
            device=device,
            dataset_path=params['dataset_path'],
            class_names=class_names,
            multilabel=bool(params['multilabel']),
            IMG_SIZE=int(params['IMG_SIZE']),
            BATCH_SIZE=int(params['BATCH_SIZE']),
            show_plots=False,  # Don't show plots in background thread
        )
        
        eval_main(cfg)
        output_queue.put("\n\n=== EVALUATION COMPLETED SUCCESSFULLY ===\n")
        output_queue.put(('done', None))
    
    except Exception as e:
        error_msg = f"\n\nERROR: {str(e)}\n\nTraceback:\n{traceback.format_exc()}\n"
        output_queue.put(error_msg)
        output_queue.put(('done', None))
       
    
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr

def main_gui():
    """Main GUI function"""
    sg.theme('DarkBlue2')
    layout = create_gui_layout()
    window = sg.Window('Training & Evaluation Configuration GUI', layout, size=(900, 900), finalize=True)
    
    output_queue = Queue()
    active_thread = None
    
    while True:
        # Check for messages from background thread
        try:
            while not output_queue.empty():
                msg = output_queue.get_nowait()
                if type(msg) == tuple:
                    active_thread = None
                else:
                    window['output_log'].update(msg, append=True)
                    window.refresh()

        except:
            pass
        
        event, values = window.read(timeout=100)
        
        if event == sg.WINDOW_CLOSED or event == 'Exit':
            break
        
        elif event == 'Run':
            # Only start if no thread is active
            if active_thread is None or not active_thread.is_alive():
                # Determine which tab is active using the tab_group key
                active_tab = values['tab_group']
                
                if active_tab == 'Training':
                    # Run TRAINING
                    try:
                        # Collect training parameters
                        params = {
                            'learning_rate': values['learning_rate'],
                            'batch_size': values['batch_size'],
                            'NUM_CLASSES': values['NUM_CLASSES'],
                            'epochs': values['epochs'],
                            'patience': values['patience'],
                            'model_name': values['model_name'],
                            'log_dir': values['log_dir'],
                            'model_save_path': values['model_save_path'],
                            'model_state_dict_save_path': values['model_state_dict_save_path'],
                            'dataset_csv_path': values['dataset_csv_path'],
                            'val_dataset_csv_path': values['val_dataset_csv_path'],
                            'weights': values['weights'],
                            'multilabel': values['multilabel'],
                        }
                        
                        # Update output log
                        window['output_log'].update('Starting TRAINING with parameters:\n', append=True)
                        for key, value in params.items():
                            window['output_log'].update(f'  {key}: {value}\n', append=True)
                        window['output_log'].update('\n' + '='*80 + '\n', append=True)
                        window.refresh()
                        
                        # Start training in background thread
                        active_thread = threading.Thread(target=run_training_with_params, args=(params, output_queue), daemon=True)
                        active_thread.start()
                    except Exception as e:
                        window['output_log'].update(f"Error starting training: {str(e)}\n", append=True)
                        window.refresh()
                
                elif active_tab == 'Evaluation':
                    # Run EVALUATION
                    try:
                        params = {
                            'model_name': values['eval_model_name'],
                            'NUM_CLASSES': values['eval_NUM_CLASSES'],
                            'model_state_dict_path': values['eval_model_state_dict_path'],
                            'dataset_path': values['eval_dataset_path'],
                            'class_names': values['eval_class_names'],
                            'multilabel': values['eval_multilabel'],
                            'IMG_SIZE': values['eval_IMG_SIZE'],
                            'BATCH_SIZE': values['eval_BATCH_SIZE'],
                        }
                        
                        # Update output log
                        window['output_log'].update('Starting EVALUATION with parameters:\n', append=True)
                        for key, value in params.items():
                            window['output_log'].update(f'  {key}: {value}\n', append=True)
                        window['output_log'].update('\n' + '='*80 + '\n', append=True)
                        window.refresh()
                        
                        # Start evaluation in background thread
                        active_thread = threading.Thread(target=run_evaluation_with_params, args=(params, output_queue), daemon=True)
                        active_thread.start()
                    except Exception as e:
                        window['output_log'].update(f"Error starting evaluation: {str(e)}\n", append=True)
                        window.refresh()
            else:
                window['output_log'].update("A process is already running. Please wait for it to finish.\n", append=True)
                window.refresh()
        
        elif event == 'Reset to Defaults':
            # Reset training tab
            for key, value in DEFAULT_TRAINING_PARAMS.items():
                if key in values:
                    window[key].update(value)
            
            # Reset evaluation tab
            for key, value in DEFAULT_EVAL_PARAMS.items():
                eval_key = f'eval_{key}'
                if eval_key in values:
                    window[eval_key].update(value)
            
            window['output_log'].update('')
    
    window.close()

if __name__ == '__main__':
    main_gui()
