import os
import torch
import torchvision
from torchvision.transforms import v2
import kagglehub

# data processing
def get_dataloaders(batch_size=32, img_size=64, val_ratio=0.2):
    path = kagglehub.dataset_download("alessiocorrado99/animals10")

    transform = v2.Compose([
        v2.ToImage(),
        v2.RGB(),                      
        v2.Resize((img_size, img_size)),
        v2.ToDtype(torch.float32, scale=True)
    ])

    dataset = torchvision.datasets.ImageFolder(
        os.path.join(path, "raw-img"), transform=transform
    )

    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size
    trainset, valset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = torch.utils.data.DataLoader(valset, batch_size=batch_size, shuffle=False)
    return trainloader, valloader


# CNN Model 
class CNN(torch.nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.conv1 = torch.nn.Conv2d(3, 32, 3, 1, padding=1)
        self.bn1 = torch.nn.BatchNorm2d(32)
        self.pool1 = torch.nn.MaxPool2d(2, 2)
        self.conv2 = torch.nn.Conv2d(32, 64, 3, 1, padding=1)
        self.bn2 = torch.nn.BatchNorm2d(64)
        self.pool2 = torch.nn.MaxPool2d(2, 2)
        self.conv3 = torch.nn.Conv2d(64, 128, 3, 1, padding=1)
        self.bn3 = torch.nn.BatchNorm2d(128)
        self.pool3 = torch.nn.MaxPool2d(2, 2)
        self.fc1 = torch.nn.Linear(128 * 8 * 8, 128)
        self.fc2 = torch.nn.Linear(128, num_classes)

    def forward(self, x):
        x = (x - self.mean) / self.std
        x = self.pool1(torch.nn.functional.relu(self.bn1(self.conv1(x))))
        x = self.pool2(torch.nn.functional.relu(self.bn2(self.conv2(x))))
        x = self.pool3(torch.nn.functional.relu(self.bn3(self.conv3(x))))
        x = torch.flatten(x, 1)                  
        x = torch.nn.functional.relu(self.fc1(x))
        x = self.fc2(x)
        return x

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total

# train model
def train(epochs=10):
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    trainloader, valloader = get_dataloaders()

    model = CNN().to(device)                          
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4) 

    for epoch in range(epochs):
        model.train()                              
        running_loss = 0.0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)  
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()               

        train_loss = running_loss / len(trainloader)  
        val_acc = evaluate(model, valloader, device)   
        print(f"Epoch {epoch+1}, Loss: {train_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    # save model
    torch.save(model.state_dict(), "cnn_base.pth")

if __name__ == "__main__":
    train()