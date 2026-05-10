import pandas as pd
import os
import torch
from torch.utils.data import Dataset
import lmdb
import pickle

class values:
    def __init__(self):
        dataFrameJson = pd.read_json("dataset/sign_to_prediction_index_map.json",typ="series")

        # Two types of vocabularies
        # For getting index of a word 
        self.vocab_word_to_idx = dataFrameJson.astype(int).to_dict()

        # For getting a word from and index
        self.vocab_idx_to_word = []
        for word in self.vocab_word_to_idx:
            self.vocab_idx_to_word.append(word)

        # This is for getting which file us used to train which word useful in finding y_values
        dataFrameCSV = pd.read_csv("dataset/train.csv")
        x = dataFrameCSV.loc[:,["sequence_id","sign"]]
        self.y_true_finder = dict(zip(x['sequence_id'].tolist(), x['sign'].tolist()))


    def getValues(self):
        return self.y_true_finder,self.vocab_idx_to_word,self.vocab_word_to_idx
    
    

# This class is for finding all the paths of all the training files and the file names will be useful later
class directories:
    def __init__(self,master_folder):

        self.training_files_directories = []
        self.training_files_names = []
        for root, dirs, files in os.walk(master_folder):
            for file in files:
                full_path = os.path.join(root, file)
                self.training_files_directories.append(full_path)
                fileName = (file.split("."))[0]
                self.training_files_names.append(fileName)

    def getDirectories(self):
        return self.training_files_directories,self.training_files_names

# Do a one time preprocessing of data and store in a db uses disk space more but reduces training time hehe
class preprocessing:
    def __init__(self):

        if not os.path.exists("preProcessedData/dataset.lmdb"):
            print("Preprocessed Data not found creating it first before training \nThis may take some time :(")

            # Using classes created above 
            file_links = directories("dataset/train_landmark_files")
            allValues = values()
            training_files_directories,training_files_names = file_links.getDirectories()
            y_true_finder = allValues.y_true_finder
            vocab_word_to_idx = allValues.vocab_word_to_idx

            # This is the DB
            dataBase = lmdb.open("preProcessedData/dataset.lmdb", map_size=int(1e11))
            transaction = dataBase.begin(write=True)

            # In a loop preprocess each video file its y value and its mask
            for index,file in enumerate(training_files_directories):

                df = pd.read_parquet(file, columns=['frame','type','x','y','landmark_index']) # This one reads only these columns which means fester hehe
                #df = pd.read_parquet(file)

                # Organize each file according to the frame number and get only right hand and left hand also fill NAN with 0
                df[['x', 'y']] = df[['x', 'y']].fillna(0)
                df = df[df['type'].isin(['left_hand','right_hand','face'])] # Faster apparently than query

                first_frame = df.iloc[0]["frame"] # getting the first frame number in each video useful for calculating lag values
                
                df = df.groupby("frame")
                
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

                for frame,group in df:
                    # Apparently 4th index in noooose
                    center_x = group.loc[(group['type'] == 'face') & (group['landmark_index'] == 4),'x'].values[0]
                    center_y = group.loc[(group['type'] == 'face') & (group['landmark_index'] == 4),'y'].values[0]

                    # Get all the coordinates of both hands and just declare lag values we will assign in edge cases later and normalization hehe
                    left_hand_x = torch.tensor(group.loc[group['type'] == 'left_hand', 'x'].values)
                    left_hand_y = torch.tensor(group.loc[group['type'] == 'left_hand', 'y'].values)

                    left_hand_x = left_hand_x - center_x
                    left_hand_y = left_hand_y - center_y

                    left_hand_x_lag_1 = None
                    left_hand_y_lag_1 = None
                    left_hand_x_lag_2 = None
                    left_hand_y_lag_2 = None
                    

                    right_hand_x = torch.tensor(group.loc[group['type'] == 'right_hand', 'x'].values)
                    right_hand_y = torch.tensor(group.loc[group['type'] == 'right_hand', 'y'].values)

                    right_hand_x = right_hand_x - center_x
                    right_hand_y = right_hand_y - center_y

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



                # Basically size of x is (384,42,6)
                # 384 frames or whole video (padded), 42 lanmark points of both hands, and each point having 6 values x,y,xlag1,ylag1,xlag2,ylag2
                #x_value = x_value.flatten(start_dim=0,end_dim=1)

                # Now finding the y true value for this x_value a word this particular sequence will predict
                y_value = y_true_finder[int(training_files_names[index])]
                # Now convert that word to an index in the vocabulary
                y_value = vocab_word_to_idx[y_value]
                
                # Finally put the three needed thingys in the DB
                data = (x_value, torch.tensor(y_value),mask)
                serialized = pickle.dumps(data)
                transaction.put(str(index).encode(), serialized)

                if (index + 1) % 5000 == 0:
                     print(f'Almost {((index / len(training_files_directories))*100):.2f}% preprocessing done')
                     transaction.commit()
                     transaction = dataBase.begin(write=True)
                
            transaction.commit()
            dataBase.close()
            print("Preprocessing Completed")





            
        else:
            print("Data already preprocessed using it :)")

# This is the dataset class of pytorch used to divide data into batches
class EmoviDataSet(Dataset):
    def __init__(self):

        #self.preprocessing = preprocessing()

        self.dataBase = None

        #self.transaction = None

        tempDB = lmdb.open("preProcessedData/dataset.lmdb",readonly=True,lock=False,readahead=False)
        tempTransaction = tempDB.begin()
        self.size = tempTransaction.stat()["entries"]
        tempDB.close()
        

    def openDB(self):
         
        if  self.dataBase is None:
            self.dataBase = lmdb.open("preProcessedData/dataset.lmdb",readonly=True,lock=False,readahead=False)
    
    def __len__(self):
        return  self.size

    def __getitem__(self, index):

        self.openDB()
        transaction = self.dataBase.begin()

        #getting from lmdb

        encoded = transaction.get(str(index).encode())
        x_value, y_value, mask = pickle.loads(encoded)

        return x_value.float(), y_value, mask
        


#test area
#lol = preprocessing()
    

    

         










# self.env = lmdb.open(
#             path,
#             readonly=True,
#             lock=False,
#             readahead=False,
#             meminit=False
#         )

# raw = txn.get(str(0).encode())
# x_value, y_value, mask = pickle.loads(raw)





