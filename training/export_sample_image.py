from torchvision import datasets
from torchvision import transforms

# Download/load dataset
dataset = datasets.FashionMNIST(
    root="../data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

# Get one sample
image, label = dataset[1]

# Save image
transforms.ToPILImage()(image).save("../sample_images/sample2.png")

print("Image saved successfully!")
print("Label:", label)