# %% [markdown]
# ### Setup Environment:
# %%
import os
import torch
from datetime import timedelta
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"

def setup_ddp():
    if torch.cuda.is_available() and "RANK" in os.environ:
        torch.distributed.init_process_group(backend="nccl", timeout=timedelta(minutes=15))
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        return True, local_rank, device

    # CPU or single-process GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, device

from src.get_dataset import get_dataset
from src.data_loader import BRSETDataset, process_labels
from src.model import FoundationalCVModel, FoundationalCVModelWithClassifier
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.optim as optim
from torchvision import transforms

import numpy as np

# loss function and optimizer
from src.FocalLoss import BinaryFocalLoss, FocalLoss

# train and test functions
from src.train import train
from src.test import test
import argparse 

# %% Constants:
# Parse command-line arguments
parser = argparse.ArgumentParser(description="Set backbone and backbone_mode for the model.")
parser.add_argument('-b','--backbone', type=str, required=True, choices=['retfound_d2_s','retfound_d2_m','dinov3_large','dinov2_large','visionfm', 'retfound'], help="Specify the backbone model (retfound_d2_s, retfound_d2_m, dinov3_large, dinov2_large, visionfm).")
parser.add_argument('-bm', '--backbone_mode', type=str, required=True, choices=['fine_tune', 'eval'], help="Specify the backbone mode ('fine_tune' or 'eval').")
parser.add_argument('-r', '--reproduce', type=bool, default=False, help="Specify if you want to reproduce the results from the article (True or False).")
args = parser.parse_args()

# Assign parsed arguments to variables
BACKBONE = args.backbone 
backbone_mode = args.backbone_mode
reproduce = args.reproduce 

# BACKBONE = 'dinov3_large'
# backbone_mode = 'eval'
# reproduce = False

print(f'Backbone: {BACKBONE}')
print(f'Backbone mode: {backbone_mode}')
if reproduce:
    print(f'Reproduce: {reproduce}')

# %%
# Constants:
DATASET = os.path.dirname(os.path.realpath(__name__))
DOWNLOAD = False
SHAPE = (224, 224)
IMAGES = os.path.join(DATASET, 'data/fundus_photos/')
LABEL = 'DR_ICDR'
TEST_SIZE = 0.3
UNDERSAMPLE = False

LABELS_PATH = os.path.join(DATASET, 'data/labels_brset.csv')
LABELS_PATH_TRAIN = os.path.join(DATASET, 'data/train_brset_nooverlap.csv') 
LABELS_PATH_VAL = os.path.join(DATASET, 'data/val_brset_nooverlap.csv')
LABELS_PATH_TEST = os.path.join(DATASET, 'data/test_brset_nooverlap.csv')

if reproduce:
    LABELS_PATH_TRAIN = os.path.join(DATASET, 'data/train_brset.csv') 
    LABELS_PATH_VAL = os.path.join(DATASET, 'data/val_brset.csv')
    LABELS_PATH_TEST = os.path.join(DATASET, 'data/test_brset.csv') 
    backbone_mode = 'fine_tune' 

IMAGE_COL = 'image_id'


"""
Dataset Mean and Std:
NORM_MEAN = [0.5896205017400412, 0.29888971649817453, 0.1107679405196557]
NORM_STD = [0.28544273712830986, 0.15905456049750208, 0.07012281660980953]

ImageNet Mean and Std:
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
"""

NORM_MEAN = None # [0.485, 0.456, 0.406]
NORM_STD = None # [0.229, 0.224, 0.225]



if BACKBONE == 'retfound':
    weights = os.path.join(DATASET, 'src/Weights/RETFound_cfp_weights.pth')
elif BACKBONE == 'retfound_d2_s':
    weights = os.path.join(DATASET, 'src/Weights/RETFound_dinov2_shanghai.pth')
elif BACKBONE == 'retfound_d2_m':
    weights = os.path.join(DATASET, 'src/Weights/RETFound_dinov2_meh.pth')
elif BACKBONE == 'dinov3_large':
    weights = os.path.join(DATASET, 'src/Weights/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
elif BACKBONE == 'visionfm':
    weights = {
        'arch' : 'vit_base',
        'image_size' : 224,
        'patch_size' : 16,
        'weights' : os.path.join(DATASET, 'src/Weights/VFM_Fundus_weights.pth')
    }   
else:
    weights = None

MODE = 'fine_tune'
# backbone_mode = 'fine_tune' 
# backbone_mode = 'eval'

HIDDEN = [128]
num_classes = 2

BATCH_SIZE = 16
NUM_WORKERS = 4

LOSS = None #'focal_loss'
OPTIMIZER = 'adam'

# Define your hyperparameters
num_epochs = 50
learning_rate = 1e-5


ddp, local_rank, device = setup_ddp()
if ddp:
    is_main_process = (torch.distributed.get_rank() == 0)
else:
    is_main_process = True


print("Using", torch.cuda.device_count(), "GPUs!")


# %% [markdown]

# Get the dataset
# df.head()
df_train = get_dataset(LABELS_PATH_TRAIN, download=DOWNLOAD, info=False)
df_val = get_dataset(LABELS_PATH_VAL, download=DOWNLOAD, info=False)
df_test = get_dataset(LABELS_PATH_TEST, download=DOWNLOAD, info=False)

# %%
# Convert into 2 classes:

# Normal = 0; Non-proliferative = 1, 2, 3; Proliferative = 4
# Map values to categories
# df[LABEL] = df[LABEL].apply(lambda x: 'Normal' if x == 0 else 'Diabetic Retinopathy')
df_train[LABEL] = df_train[LABEL].apply(lambda x: 'Normal' if x == 0 else 'Diabetic Retinopathy')
df_val[LABEL] = df_val[LABEL].apply(lambda x: 'Normal' if x == 0 else 'Diabetic Retinopathy')
df_test[LABEL] = df_test[LABEL].apply(lambda x: 'Normal' if x == 0 else 'Diabetic Retinopathy')
df_train['camera'] = df_train['camera'].apply(lambda x: 0 if x == 'Canon CR' else 1 if x == 'NIKON NF5050' else 2)
df_val['camera'] = df_val['camera'].apply(lambda x: 0 if x == 'Canon CR' else 1 if x == 'NIKON NF5050' else 2)
df_test['camera'] = df_test['camera'].apply(lambda x: 0 if x == 'Canon CR' else 1 if x == 'NIKON NF5050' else 2)

# %% [markdown]
# ### Dataloaders

# %%
# Train the one hot encoder on the train set and get the labels for the test and validation sets:
train_labels, mlb, train_columns = process_labels(df_train, col=LABEL)

# %%
# Define the target image shape

train_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(SHAPE),
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip(),  # Randomly flip the image horizontally
    transforms.RandomRotation(50),  # Randomly rotate the image by up to 10 degrees
])

if NORM_MEAN is not None and NORM_STD is not None:
    train_transforms.transforms.append(transforms.Normalize(mean=NORM_MEAN, std=NORM_STD))

test_transform = transforms.Compose([
    transforms.Resize(SHAPE),
    transforms.ToTensor(),
])

if NORM_MEAN is not None and NORM_STD is not None:
    test_transform.transforms.append(transforms.Normalize(mean=NORM_MEAN, std=NORM_STD))
 
# %%
# Create the custom dataset
train_dataset = BRSETDataset(
    df_train, 
    IMAGE_COL, 
    IMAGES, 
    LABEL, 
    mlb, 
    train_columns, 
    transform=train_transforms
)

test_dataset = BRSETDataset(
    df_test, 
    IMAGE_COL, 
    IMAGES, 
    LABEL, 
    mlb, 
    train_columns, 
    transform=test_transform
)

val_dataset = BRSETDataset(
    df_val, 
    IMAGE_COL, 
    IMAGES, 
    LABEL, 
    mlb, 
    train_columns, 
    transform=test_transform
)

if ddp:
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
else:
    train_sampler = None


train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler, shuffle=(train_sampler is None), num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory = (device.type == "cuda"))
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory = (device.type == "cuda"))

# %%
# Print 6 samples with their labels
# Iterate through the DataLoader and plot the images with labels
# if not ddp:
#     for batch in train_dataloader:
#         images, labels = batch['image'], batch['labels']
#         for i in range(len(images)):
#             if i == 6:
#                 break
#             plt.subplot(2, 3, i + 1)
#             plt.imshow(images[i].permute(1, 2, 0))  # Permute to (H, W, C) from (C, H, W)
#             plt.title(f"Label: {labels[i]}")
#             plt.axis('off')
#         plt.show()
#         break

# %% [markdown]
# ### Model

# %%
# Create the model
backbone_model = FoundationalCVModel(backbone=BACKBONE, mode=backbone_mode, weights=weights)
model = FoundationalCVModelWithClassifier(backbone_model, hidden=HIDDEN, num_classes=num_classes, mode=MODE, backbone_mode=backbone_mode)
model.to(device)

print(
    f"[rank {torch.distributed.get_rank() if ddp else 0}] "
    f"num params = {sum(p.numel() for p in model.parameters())}"
)

if ddp:
    model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        static_graph=True,
        broadcast_buffers=False,
        find_unused_parameters=False
    )


# %% [markdown]
# ### Training:

# %%
if LOSS == 'focal_loss':
    class_distribution = train_dataloader.dataset.labels.sum(axis=0)
    print(f'Class distribution: {class_distribution}')
    class_dis = np.array(class_distribution)
    class_weights =1-class_dis/np.sum(class_dis)
    weights = torch.tensor(class_weights).to(device)
    #criterion = FocalLoss()  # Focal Loss
    criterion = FocalLoss(gamma=2, alpha=weights)
else:
    # Assuming train_loader.dataset.labels is a one-hot representation
    class_indices = np.argmax(train_dataloader.dataset.labels, axis=1)

    # Compute class weights using class indices
    class_weights = compute_class_weight('balanced', classes=np.unique(class_indices), y=class_indices)
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights).to(device)
    #criterion = nn.BCEWithLogitsLoss() # Binary Cross-Entropy Loss

if OPTIMIZER == 'adam':
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
elif OPTIMIZER == 'adamw':
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate)
else:
    optimizer = optim.SGD(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate, momentum=0.9)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=4)
# %%
model = train(model, train_dataloader, val_dataloader, criterion, optimizer, DATASET, scheduler, num_epochs=num_epochs, save=True, device=device, 
              backbone=f'FT_{BACKBONE}_{backbone_mode}_binary_{LABEL}', train_sampler=train_sampler, is_main_process=is_main_process)

# %% [markdown]
# ### Test

# %%
path = os.path.join(DATASET, f'output/models/activation/FT_{BACKBONE}_{backbone_mode}_binary_{LABEL}_best.pth')

# All ranks load the SAME checkpoint
net = torch.load(path, map_location=device)

# Handle DDP / non-DDP key differences
if ddp:
    model.module.load_state_dict(net, strict=False)
else:
    model.load_state_dict(net, strict=False)


# %%
if is_main_process:
    test(model, test_dataloader, saliency=False, device=device, save_prob=True,prob_name=f'FT_{BACKBONE}_{backbone_mode}_binary_newsoftmax')


# %%
old_path = os.path.join(DATASET, f'output/models/activation/FT_{BACKBONE}_{backbone_mode}_binary_{LABEL}_best_oldsigmoid.pth')
if os.path.exists(old_path):
    print(f"Old model checkpoint found at {old_path}. Loading old model for testing.")
    old_net = torch.load(old_path, map_location=device)
    if ddp:
        model.module.load_state_dict(old_net, strict=False)
    else:
        model.load_state_dict(old_net, strict=False)

    if is_main_process:
        test(model, test_dataloader, saliency=False, device=device, save_prob=True,prob_name=f'FT_{BACKBONE}_{backbone_mode}_binary_oldsigmoid')
else:
    print(f"No old model checkpoint found at {old_path}. Skipping old model testing.")
#%% frees distributed resources
if ddp:
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()
