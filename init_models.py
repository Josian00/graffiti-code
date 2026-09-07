from torchvision.models import resnet18, resnet50, googlenet, mobilenet_v3_large, squeezenet1_1, alexnet, AlexNet_Weights, convnext, swin_v2_t, vision_transformer, efficientnet
from torch import nn
from deepten import DeepTEN
import timm

def _init_resnet50(device, NUM_CLASSES):
    model = resnet50()
    model.load_state_dict(resnet50(weights="DEFAULT").state_dict())
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(device)

def _init_resnet18(device, NUM_CLASSES):
    model = resnet18()
    model.load_state_dict(resnet18(weights="DEFAULT").state_dict())
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(device)

def _init_googlenet(device, NUM_CLASSES):
    model = googlenet(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model.to(device)

def _init_mobilenet(device, NUM_CLASSES):
    model = mobilenet_v3_large(weights="DEFAULT")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, NUM_CLASSES)
    return model.to(device)

def _init_squeezenet(device, NUM_CLASSES):
    model = squeezenet1_1(weights="DEFAULT")
    model.classifier[1] = nn.Conv2d(512, NUM_CLASSES, kernel_size=1)
    model.num_classes = NUM_CLASSES
    return model.to(device)

def _init_alexnet(device, NUM_CLASSES):
    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, NUM_CLASSES)
    return model.to(device)

def _init_convnext(device, NUM_CLASSES):
    model = convnext.convnext_tiny(weights="DEFAULT")
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    return model.to(device)

def _init_efficientnet(device, NUM_CLASSES):
    model = efficientnet.efficientnet_v2_s(weights="DEFAULT")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    return model.to(device)

def _init_swin(device, NUM_CLASSES):
    model = swin_v2_t(weights="DEFAULT")
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    return model.to(device)

def _init_vit(device, NUM_CLASSES):
    model = vision_transformer.vit_b_16(weights=vision_transformer.ViT_B_16_Weights.IMAGENET1K_V1).to(device)
    model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)
    return model.to(device)

def _init_deepten(device, NUM_CLASSES):
    model = DeepTEN(num_classes=NUM_CLASSES)
    model.to(device)
    return model

def _init_swint(device, NUM_CLASSES):
    model = swin_v2_t(weights='DEFAULT').to(device)
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model = model.to(device)
    return model

def _init_deit(device, NUM_CLASSES):
    model = timm.create_model('deit_tiny_patch16_224', pretrained=True)
    model.head = nn.Linear(model.head.in_features, NUM_CLASSES)
    model = model.to(device)
    return model

def _init_dino(device, NUM_CLASSES):
    model = timm.create_model('vit_small_plus_patch16_dinov3_qkvb.lvd1689m', pretrained=True)
    model.reset_classifier(num_classes=NUM_CLASSES, global_pool='token')
    model = model.to(device)
    return model

model_zoo = {
    "resnet50": lambda device, NUM_CLASSES: _init_resnet50(device, NUM_CLASSES),
    "resnet18": lambda device, NUM_CLASSES: _init_resnet18(device, NUM_CLASSES),
    "googlenet": lambda device, NUM_CLASSES: _init_googlenet(device, NUM_CLASSES),
    "mobilenet_v3": lambda device, NUM_CLASSES: _init_mobilenet(device, NUM_CLASSES),
    "squeezenet": lambda device, NUM_CLASSES: _init_squeezenet(device, NUM_CLASSES),
    "alexnet": lambda device, NUM_CLASSES: _init_alexnet(device, NUM_CLASSES),
    "convnext_tiny": lambda device, NUM_CLASSES: _init_convnext(device, NUM_CLASSES),
    "vit": lambda device, NUM_CLASSES: _init_vit(device, NUM_CLASSES),
    "deepten": lambda device, NUM_CLASSES: _init_deepten(device, NUM_CLASSES),
    "efficientnet": lambda device, NUM_CLASSES: _init_efficientnet(device, NUM_CLASSES),
    "swint": lambda device, NUM_CLASSES: _init_swint(device, NUM_CLASSES),
    "deit": lambda device, NUM_CLASSES: _init_deit(device, NUM_CLASSES),
    "dino": lambda device, NUM_CLASSES: _init_dino(device, NUM_CLASSES)
    }
