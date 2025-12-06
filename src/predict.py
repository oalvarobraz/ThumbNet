import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from models.model import ThumbNetMultiTask
import os
import sys

CLASSES = [
    'Gaming',       # 0
    'Sports',       # 1
    'Music',        # 2
    'Science_Tech'  # 3
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "models/best_thumbnet_multitask.pth"

def format_views(number):
    if number >= 1_000_000:
        return f"{number/1_000_000:.1f}M"
    elif number >= 1_000:
        return f"{number/1_000:.0f}k"
    else:
        return str(int(number))

def predict(image_path):

    model = ThumbNetMultiTask(len(CLASSES))

    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    else:
        print(f"Erro: Modelo não encontrado no caminho: {MODEL_PATH}")
        return
    
    model.to(DEVICE)
    # colocando no modo de avaliação
    model.eval()

    try:
        image_original = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Erro: Imagem não encontrada: {e}")
        return

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image_tensor = transform(image_original)

    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred_logits, pred_log_views = model(image_tensor)

        probs = torch.nn.functional.softmax(pred_logits, dim=1)
        score, predicted_idx = torch.max(probs, 1)
        predicted_class = CLASSES[predicted_idx.item()]
        confidence = score.item() * 100

        log_val = pred_log_views.item()
        predicted_views = 10 ** log_val
        predicted_views = max(0, predicted_views)

    views_formatted = format_views(predicted_views)
    print(f"Categoria: {predicted_class} (Confiança: {confidence:.2f}%)")
    print(f"Estimativa de Views: {int(predicted_views):,} ({views_formatted})")
    print(f"Log Output (Raw): {log_val:.4f}")

    print("\nProbabilidades por Classe:")
    for i, prob in enumerate(probs[0]):
        print(f"  {CLASSES[i]}: {prob.item()*100:.2f}%")
    
    plt.figure(figsize=(8, 6))
    plt.imshow(image_original)
    
    title = f"Pred: {predicted_class} | Views: ~{views_formatted}"
    plt.title(title, color='blue', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    output_filename = f"multitask_result_{os.path.basename(image_path)}"
    plt.savefig(output_filename)
    print(f"\nImagem salva em: {output_filename}")
    plt.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        import glob
        import random
        
        extensoes = ['*.jpg', '*.jpeg', '*.png', '*.webp']
        lista_imagens = []
        
        for ext in extensoes:
            lista_imagens.extend(glob.glob(f"data/samples/{ext}"))

        try:
            if len(lista_imagens) > 0:
                img_path = random.choice(lista_imagens)
                print(f"Selecionada imagem aleatória de teste: {img_path}")
            else:
                print("ERRO: Nenhuma imagem encontrada em 'data/samples/'.")
                print("Dica: Mova suas imagens de teste (mine.webp, futebol.jpg) para lá.")
                sys.exit()
        except Exception as e:
            print(f"Erro ao buscar imagem automática: {e}")
            sys.exit()

    predict(img_path)