import torch
import torch.nn as nn
import torch.optim as optim
import os
from model import SignLanguagePredictor
from torch.utils.data import DataLoader,random_split
from readData import EmoviDataSet,preprocessing
import matplotlib.pyplot as plt

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 

    # U should prolly set the batch size accordingly to your own cpu
    # Hyper Parameters
    learning_rate = 0.0001  
    epochs = 100         
    batch_size = 32
    CPU_Cores = os.cpu_count() // 2 # Musntnt be greater than ur CPU cores obv

    
    # preprocessing data then storing it for speeeeeeeed
    preProcessing = preprocessing()

    # Data loader to do batch training cuz my gpu smol :(
    dataset = EmoviDataSet()
    trainingDataSize = int(0.8*len(dataset))
    validationDataSize = len(dataset) - trainingDataSize
    trainingDataSet,validationDataSet = random_split(dataset,[trainingDataSize,validationDataSize])

    trainingLoader = DataLoader(trainingDataSet, batch_size=batch_size, shuffle=True,num_workers=CPU_Cores,pin_memory=True,persistent_workers=True,prefetch_factor=2)
    validationLoader = DataLoader(validationDataSet, batch_size=batch_size, shuffle=False,num_workers=CPU_Cores,pin_memory=True,persistent_workers=True,prefetch_factor=2)


    # Model loss function etc

    model = SignLanguagePredictor().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate,weight_decay=1e-4) 

    # After updating model many time we realized we had smol gpu so scaler :) only for float16 though
    #scaler = GradScaler()

    lowest_loss = float("inf")
    which_epoch = 1

    trainLossList = []
    valLossList = []


    for epoch in range(epochs):

        # training model in each epoch
        model.train()

        total_loss = 0
        correct = 0
        total = 0

        # Iteratively get a batch of x and y values we got from our training dataset and set the device ideally to gpu and make sure dtype is ok
        for x_value, y_value, mask in trainingLoader:

            x_value = x_value.to(device).float()
            y_value = y_value.to(device).long()
            mask = mask.to(device)

            # Forward propagation
            logits = model(x_value,mask)

            # Loss Function
            loss = criterion(logits, y_value)
            total_loss += loss.item()

            # Back Propagation the three line mantra
            optimizer.zero_grad()
            loss.backward()
            #gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == y_value).sum().item()
            total += y_value.size(0)


        # validating model in each epoch
        model.eval()

        validation_total_loss = 0
        validation_correct = 0
        validation_total = 0

        # Iteratively get a batch of x and y values we got from our validation dataset and set the device ideally to gpu and make sure dtype is ok
        # Also dont save grads or derivation history cuz we not back propping in this step so no need for it

        with torch.no_grad():
            for x_value, y_value, mask in validationLoader:

                x_value = x_value.to(device).float()
                y_value = y_value.to(device).long()
                mask = mask.to(device)

                # Forward propagation
                logits = model(x_value,mask)

                # Loss Function
                loss = criterion(logits, y_value)
                validation_total_loss += loss.item()

                preds = torch.argmax(logits, dim=1)
                validation_correct += (preds == y_value).sum().item()
                validation_total += y_value.size(0)




        avg_loss = total_loss / len(trainingLoader)
        accuracy = correct / total

        validation_avg_loss = validation_total_loss / len(validationLoader)
        validation_accuracy = validation_correct / validation_total


        if validation_avg_loss < lowest_loss:
            lowest_loss = validation_avg_loss
            which_epoch = epoch+1
            torch.save(model.state_dict(), "savedWeights/best_weights.pth")

        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={accuracy:.4f}, Validation Loss={validation_avg_loss:.4f}, Validation Acc={validation_accuracy:.4f}")
        trainLossList.append(float(f"{avg_loss:.4f}"))
        valLossList.append(float(f"{validation_avg_loss:.4f}"))







    epochList = range(1, len(trainLossList) + 1)


    print(f"Epoch with lowest loss and saved weights : {which_epoch}")
    plt.plot(epochList, trainLossList, 'g', label='Training loss')
    plt.plot(epochList, valLossList, 'b', label='Validation loss')
    plt.title('Loss Graph')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()