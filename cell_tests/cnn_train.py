import numpy as np
import polars as pl
import pandas as pd
from scipy import stats
#import torch
#import test as t
#from utils import functions
import matplotlib.pyplot as plt
import glob 
import os
import torch.multiprocessing as mp
import shutil
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms as T
import torch

import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP

class CellImage(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file, index_col = 0)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = Image.open(img_path).convert('RGB')
#        image = np.array(image)
        
        label = self.img_labels.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label


class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 53 * 53, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        self.fc4 = nn.Linear(10,2)
#        self.fc5 = nn.Linear(21,2)
        

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        x = F.softmax(x, dim = 1)
        return x

def load_data(root, transformation = None, bs = 64, shuffle = True):
    path_train = root + 'train/'
    path_test = root + 'test/'
    path_valid = root + 'valid/'
    
    train_data = CellImage(path_train + 'train_labels.csv',path_train, transform = transformation)
    test_data = CellImage(path_test + 'test_labels.csv', path_test, transform = transformation)
    valid_data = CellImage(path_valid + 'valid_labels.csv', path_valid, transform = transformation)
    

    train_loader = DataLoader(train_data, batch_size = bs, shuffle = shuffle)
    test_loader = DataLoader(test_data, batch_size = bs, shuffle = shuffle)
    val_loader = DataLoader(valid_data, batch_size = bs, shuffle = shuffle)

    return train_loader, test_loader, val_loader

def train(model, data_loader, criterion, optimizer):
    label_dict = {'parasitized' : 1, 'uninfected' : 0}
    loss_p_epoch = []
    for epoch in range(10):
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(tqdm(data_loader)):
            # get the inputs; data is a list of [inputs, labels]
            labels = torch.tensor([label_dict[x] for x in labels])
            
            # zero the parameter gradients
            optimizer.zero_grad()
        
            # forward + backward + optimize
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            # print statistics
            tqdm.write(f'Epoch {epoch+1}, samples used {(i+1)*64:5d}, loss per batch: {loss.item():.3f}')
        loss_p_epoch.append(running_loss/len(data_loader))
        tqdm.write(' ')
        tqdm.write(f'Average loss for this epoch is {running_loss/len(data_loader)}')
        tqdm.write(' ')
    return loss_p_epoch


def main():
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = '/Users/andrew/Documents/crop/Cell_image_dataset/'
    mean, std, im_size = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 224
    tfs = T.Compose([T.Resize((im_size, im_size)),T.ToTensor(), T.Normalize(mean = mean, std = std)])
    train_loader, test_loader, valid_loader = load_data(root, transformation = tfs)

    model = ConvNet()
    
    model.share_memory() 
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    processes = []
    
    losses = train(model, train_loader, criterion, optimizer)

    PATH = './cell_cnn.pth'
    torch.save(model.state_dict(), PATH)
    
    pd.DataFrame(losses, columns = ['loss']).to_csv('./loss_p_epoch.csv')
    
if __name__ == '__main__':
    main()
        



        



