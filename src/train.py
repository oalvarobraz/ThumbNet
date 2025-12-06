import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from data.dataset import ThumbnailDataset
from models.model import ThumbNetMultiTask
from torchvision import transforms
from tqdm import tqdm
import pandas as pd

# Hiperparâmetros
BATCH_SIZE = 32
LR = 0.001
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PATIENCE = 4

def main():
    print(f"Iniciando Treinamento no dispositivo: {DEVICE}")

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomHorizontalFlip(p=0.5),
        #transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
        #transforms.RandomRotation(degrees=15)
    ])

    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    try:
        full_dataset_ref = ThumbnailDataset(csv_file="data/raw/metadata.csv", root_dir="data/raw/images")
    except FileNotFoundError:
        print("Erro: Arquivo metadata.csv ou pasta de imagens não encontrados.")
        return

    train_size = int(0.8 * len(full_dataset_ref))
    val_size = len(full_dataset_ref) - train_size
    
    ds_train_subset, ds_val_subset = random_split(full_dataset_ref, [train_size, val_size])

    train_indices = ds_train_subset.indices
    val_indices = ds_val_subset.indices

    train_dataset = ThumbnailDataset(csv_file="data/raw/metadata.csv", root_dir="data/raw/images", transform=transform_train)

    train_dataset_full = ThumbnailDataset(csv_file="data/raw/metadata.csv", root_dir="data/raw/images", transform=transform_train)

    val_dataset_full = ThumbnailDataset(csv_file="data/raw/metadata.csv", root_dir="data/raw/images", transform=transform_val)

    train_dataset = Subset(train_dataset_full, train_indices)
    val_dataset = Subset(val_dataset_full, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Dados carregados: {len(train_dataset)} treino, {len(val_dataset)} validação.")

    model = ThumbNetMultiTask(num_classes=4).to(DEVICE)
    
    criterion_class = nn.CrossEntropyLoss()
    criterion_views = nn.MSELoss()
    
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)

    best_acc = 0
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        train_correct = 0
        
        loop = tqdm(train_loader, desc=f"Época {epoch+1}/{EPOCHS} [Treino]")
        
        for inputs, labels, views in loop:
            inputs, labels, views = inputs.to(DEVICE), labels.to(DEVICE), views.to(DEVICE)

            # Zero Grad
            optimizer.zero_grad()
            
            # Forward
            pred_class, pred_views = model(inputs)

            pred_views = pred_views.squeeze()
            
            loss_c = criterion_class(pred_class, labels)
            loss_v = criterion_views(pred_views, views)

            total_loss = loss_c + loss_v
            
            # Backward
            total_loss.backward()
            optimizer.step()

            # Métricas
            train_loss += total_loss.item()
            train_correct += (pred_class.argmax(1) == labels).sum().item()
            
            # Atualiza barra de progresso
            loop.set_postfix(loss=total_loss.item())

        model.eval()
        val_loss = 0.0
        val_correct = 0
        
        with torch.no_grad():
            for inputs, labels, views in val_loader:
                inputs, labels, views = inputs.to(DEVICE), labels.to(DEVICE), views.to(DEVICE)

                pred_class, pred_views = model(inputs)
                pred_views = pred_views.squeeze()

                loss_c = criterion_class(pred_class, labels)
                loss_v = criterion_views(pred_views, views)

                loss = loss_c + loss_v

                val_loss += loss.item()
                val_correct += (pred_class.argmax(1) == labels).sum().item()

 
        avg_train_loss = train_loss / len(train_loader)
        acc_train = train_correct / len(train_dataset)
        
        avg_val_loss = val_loss / len(val_loader)
        acc_val = val_correct / len(val_dataset)

        if acc_val > best_acc:
            best_acc = acc_val
            patience_counter = 0
            torch.save(model.state_dict(), 'models/best_thumbnet_multitask.pth')
            print(f" -> Modelo Salvo! Nova Best Acc: {best_acc:.2f}%")
        else:
            patience_counter += 1
            print(f" -> Sem melhoria ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                print("Early stopping triggered")
                break

        print(f"Epoch {epoch+1}:")
        print(f"  Train -> Loss: {avg_train_loss:.4f} | Acc: {acc_train*100:.2f}%")
        print(f"  Val  -> Loss: {avg_val_loss:.4f} | Acc: {acc_val*100:.2f}%")
        print("-" * 30)

if __name__ == "__main__":
    main()