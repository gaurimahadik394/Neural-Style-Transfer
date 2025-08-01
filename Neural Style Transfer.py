import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models,transformers
from PIL import Image
import matplotlib.pyplot as plt
import copy

#Device configuration(GPU if available)
device=torch.device("cuda" if torch.cuda.is_available()else"cpu")

#Image loading and preprocessing
def load_image(img_path,max_size=400,shape=None):
    image=Image.open(img_path).convert('RGB')
    size=max_size if max(image.size)>max_size else max(image.size)
    if shape:
        size=shape
     in_transform=transforms.Compose([
         transforms.Resize((size,size)),
         transforms.TOTensor(),
         transforms.Normalize(
             mean=[0.485,0.456,0.406],
             std=[0.229,0.224,0.225]
         )
     ])
image=in_transform(image)
[:3,:,:].unsqueeze(0)
return image.to (device)

#Display image
def imshow(tensor,title=None):
    image=tensor.cup().clone().detach().squeeze(0)
    image=image.numpy().transpose(1,2,0)
    image=image*[0.229,0.224,0.225]+[0.485,0.456,0.406]

    #Unnormalize
    image=image.clip(0,1)
    plt.imshow(image)
    if title:
        plt.title(title)
        plt.axis('off')
        plt.show()

        #Load content and style images
        content=load_image("your_photo.jpg")
        style=load_image("your_style.jpg",
        shape=content.shape[-2:])

        #Show images
        imshow(content,title='Content Image')
        imshow(style,title='Style Image')

        #Load pre-trained VGG19
        vgg=models.vgg19(pretrained=True).features.to(device).eval()

        #Freeze parameters
        for param in vgg.parameters():
            param.requires_grad_(False)

            #Define layers to use
            def get_features(image,model,layers=None):
                if layers is None:
                    layers={
                        '0': 'conv1_1',
                        '5': 'conv2_1',
                        '10': 'conv3_1',
                        '19': 'conv4_1',     #content
                        '21': 'conv4_2',
                        '28': 'conv4_1',


                    }
