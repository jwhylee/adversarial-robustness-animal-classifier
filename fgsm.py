# visualize_fgsm.py
import torch
import matplotlib.pyplot as plt
from model import CNN, get_dataloaders

CLASSES = ["cane", "cavallo", "elefante", "farfalla", "gallina",
           "gatto", "mucca", "pecora", "ragno", "scoiattolo"]

device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")

model = CNN().to(device)
model.load_state_dict(torch.load("cnn_base.pth", map_location=device))
model.eval()
criterion = torch.nn.CrossEntropyLoss()


def fgsm_attack(images, labels, eps):
    images = images.clone().detach().to(device)
    labels = labels.to(device)
    if eps == 0:
        return images                       # 원본
    images.requires_grad_(True)
    loss = criterion(model(images), labels)
    model.zero_grad()
    loss.backward()
    return torch.clamp(images + eps * images.grad.sign(), 0, 1).detach()


EPSILONS = [0.0, 0.01, 0.03, 0.05, 0.1]
N_SAMPLES = 7                               # 보여줄 이미지 장수(행)

# 샘플 가져오기
_, valloader = get_dataloaders()
images, labels = next(iter(valloader))
images, labels = images[:N_SAMPLES], labels[:N_SAMPLES]

fig, axes = plt.subplots(N_SAMPLES, len(EPSILONS),
                         figsize=(2.4 * len(EPSILONS), 2.6 * N_SAMPLES))

for row in range(N_SAMPLES):
    img = images[row:row+1]                 # (1,3,64,64) 배치 차원 유지
    label = labels[row:row+1]
    for col, eps in enumerate(EPSILONS):
        adv = fgsm_attack(img, label, eps)
        with torch.no_grad():
            probs = torch.softmax(model(adv), dim=1)[0]
        pred = probs.argmax().item()

        ax = axes[row, col]
        ax.imshow(adv[0].cpu().permute(1, 2, 0).numpy())  # (H,W,C)
        correct = (pred == label.item())
        ax.set_title(f"eps={eps}\n{CLASSES[pred]} ({probs[pred]:.0%})",
                     color="green" if correct else "red", fontsize=9)
        ax.axis("off")
    # 행 왼쪽에 정답 라벨 표시
    axes[row, 0].set_ylabel(CLASSES[label.item()], fontsize=10)

plt.tight_layout()
plt.savefig("fgsm_samples.png", dpi=120)
print("saved -> fgsm_samples.png")
