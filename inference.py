import torch
from model import SignLanguagePredictor
from readData import values

allValues = values()
_,vocab_index_to_word,_ = allValues.getValues()


def preprocessRawHTTPList(frames):
     # for lag calculation we need to store previous 2 frame values sooooooo
        prev_left_hand_x = None
        prev_left_hand_y = None
        prev_prev_left_hand_x = None
        prev_prev_left_hand_y = None

        prev_right_hand_x = None
        prev_right_hand_y = None
        prev_prev_right_hand_x = None
        prev_prev_right_hand_y = None

        # Now for the file get values for each frame and concatante them then put all the frames in one tensor
        list_of_frames = []

        # Used to detect which frame we on and helpful in computing lages
        frame_number = 0

        for frame  in frames:

            # Get all the coordinates of both hands and just declare lag values we will assign in edge cases later and normalization hehe
            left_hand_x = torch.tensor([lm.x for lm in frame.leftHandLandmarks], dtype=torch.float32)
            left_hand_y = torch.tensor([lm.y for lm in frame.leftHandLandmarks], dtype=torch.float32)

            left_hand_x = left_hand_x - frame.nose.x
            left_hand_y = left_hand_y - frame.nose.y

            left_hand_x_lag_1 = None
            left_hand_y_lag_1 = None
            left_hand_x_lag_2 = None
            left_hand_y_lag_2 = None
                    

            right_hand_x = torch.tensor([lm.x for lm in frame.rightHandLandmarks], dtype=torch.float32)
            right_hand_y = torch.tensor([lm.y for lm in frame.rightHandLandmarks], dtype=torch.float32)

            right_hand_x = right_hand_x - frame.nose.x
            right_hand_y = right_hand_y - frame.nose.y

            right_hand_x_lag_1 = None
            right_hand_y_lag_1 = None
            right_hand_x_lag_2 = None
            right_hand_y_lag_2 = None

            # Different edge cases for lag values

            # If it is the first frame of the video so no previous frames so no lag
            if frame_number == 0:

                left_hand_x_lag_1 = torch.zeros(21)
                left_hand_y_lag_1 = torch.zeros(21)
                left_hand_x_lag_2 = torch.zeros(21)
                left_hand_y_lag_2 = torch.zeros(21)

                prev_left_hand_x = left_hand_x
                prev_left_hand_y = left_hand_y

                right_hand_x_lag_1 = torch.zeros(21)
                right_hand_y_lag_1 = torch.zeros(21)
                right_hand_x_lag_2 = torch.zeros(21)
                right_hand_y_lag_2 = torch.zeros(21)

                prev_right_hand_x = right_hand_x
                prev_right_hand_y = right_hand_y

            # Just the frame after the first frame or second frame so lag 2 will not exist
            elif frame_number == 1:
                left_hand_x_lag_1 = left_hand_x - prev_left_hand_x
                left_hand_y_lag_1 = left_hand_y - prev_left_hand_y
                left_hand_x_lag_2 = torch.zeros(21)
                left_hand_y_lag_2 = torch.zeros(21)

                prev_prev_left_hand_x = prev_left_hand_x
                prev_prev_left_hand_y = prev_left_hand_y
                prev_left_hand_x = left_hand_x
                prev_left_hand_y = left_hand_y

                right_hand_x_lag_1 = right_hand_x - prev_right_hand_x
                right_hand_y_lag_1 = right_hand_y - prev_right_hand_y
                right_hand_x_lag_2 = torch.zeros(21)
                right_hand_y_lag_2 = torch.zeros(21)

                prev_prev_right_hand_x = prev_right_hand_x
                prev_prev_right_hand_y = prev_right_hand_y
                prev_right_hand_x = right_hand_x
                prev_right_hand_y = right_hand_y

            # Any other frame after the previous 2 edge cases
            elif frame_number > 1:
                left_hand_x_lag_1 = left_hand_x - prev_left_hand_x
                left_hand_y_lag_1 = left_hand_y - prev_left_hand_y
                left_hand_x_lag_2 = left_hand_x - prev_prev_left_hand_x
                left_hand_y_lag_2 = left_hand_y - prev_prev_left_hand_y

                prev_prev_left_hand_x = prev_left_hand_x
                prev_prev_left_hand_y = prev_left_hand_y
                prev_left_hand_x = left_hand_x
                prev_left_hand_y = left_hand_y

                right_hand_x_lag_1 = right_hand_x - prev_right_hand_x
                right_hand_y_lag_1 = right_hand_y - prev_right_hand_y
                right_hand_x_lag_2 = right_hand_x - prev_prev_right_hand_x
                right_hand_y_lag_2 = right_hand_y - prev_prev_right_hand_y

                prev_prev_right_hand_x = prev_right_hand_x
                prev_prev_right_hand_y = prev_right_hand_y
                prev_right_hand_x = right_hand_x
                prev_right_hand_y = right_hand_y

            frame_number+=1
                
            # Concatante them but keep indexes or positions and all information about it grouped together idk how

            left = torch.stack([left_hand_x, left_hand_y], dim=1)          
            left_lag1 = torch.stack([left_hand_x_lag_1, left_hand_y_lag_1], dim=1)
            left_lag2 = torch.stack([left_hand_x_lag_2, left_hand_y_lag_2], dim=1)
            left_features = torch.cat([left, left_lag1, left_lag2], dim=1)

            right = torch.stack([right_hand_x, right_hand_y], dim=1)          
            right_lag1 = torch.stack([right_hand_x_lag_1, right_hand_y_lag_1], dim=1)
            right_lag2 = torch.stack([right_hand_x_lag_2, right_hand_y_lag_2], dim=1)
            right_features = torch.cat([right, right_lag1, right_lag2], dim=1)

            single_frame = torch.cat([left_features, right_features], dim=0)
            #single_frame = single_frame.flatten()
            list_of_frames.append(single_frame)

        x_value = torch.stack(list_of_frames)

        # If number of frames below apply padding and if above (technically impossibleeee) apply sampling also set the mask for the transformer
        size = x_value.shape[0]
        mask = torch.zeros(384,dtype=torch.bool)


        if size < 384:
            padding = torch.zeros(384-size,42,6)
            x_value = torch.cat([x_value,padding],dim=0)
            mask[size:len(mask)] = True
        elif size > 384:
            indexes =  torch.linspace(0,size-1,384,dtype=torch.long)
            x_value = x_value[indexes]

        
        return x_value,mask





device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SignLanguagePredictor().to(device)

model.load_state_dict(
    torch.load(
        "savedWeights/best_weights.pth",
        map_location=device
    )
)

model.eval()


def predict(frames):

    x_value, mask = preprocessRawHTTPList(frames)

    x_value = x_value.unsqueeze(0).to(device).float()
    mask = mask.unsqueeze(0).to(device)

    # inference
    with torch.no_grad():
        logits = model(x_value, mask)

    prediction = torch.argmax(logits, dim=1).item()

    #ONLY FOR TESTING
    probabilities = torch.softmax(logits, dim=1)
    confidence, _ = torch.max(probabilities, dim=1)

    return prediction,vocab_index_to_word[prediction],confidence