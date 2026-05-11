import torch
import torch.nn as nn




class SignLanguagePredictor(nn.Module):

    def __init__(self):
        super().__init__()

        feature_size = 6
        vocab_size = 250
        embedding_dimension=128
        n_heads=4
        num_layers=3
        feed_forward_dimension=512
        dropout=0.3
        number_of_frame=384

        self.input = nn.Linear(feature_size,embedding_dimension)

        self.landmark_embedding = nn.Embedding(42,embedding_dimension)

        self.temporal_embedding = nn.Parameter(torch.randn(1, number_of_frame, 1, embedding_dimension))

        self.frame_projection = nn.Linear(42 * embedding_dimension, embedding_dimension)

        self.encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dimension,nhead=n_heads,dim_feedforward=feed_forward_dimension,dropout=dropout,activation='gelu',batch_first=True)

        self.transformer = nn.TransformerEncoder(self.encoder_layer,num_layers=num_layers,)

        self.normalize = nn.LayerNorm(embedding_dimension)

        self.dropout = nn.Dropout(dropout)

        self.output = nn.Linear(embedding_dimension,vocab_size)

    def forward(self,x,mask):

        Batch_size,number_of_frames,landmarks,feautures = x.shape

        x = self.input(x)

        #x = x + self.positional_embedding[:, :x.size(1), :]


        # for each landmark information
        landmark_embeddings_actual = torch.arange(landmarks,device=x.device)
        landmark_embeddings_actual = self.landmark_embedding(landmark_embeddings_actual)
        # shape is (42,embedding_dimension) so we have to make it so x can be added so (1,1,42,embedding_dimension)
        landmark_embeddings_actual = landmark_embeddings_actual.unsqueeze(0).unsqueeze(0)
        x = x + landmark_embeddings_actual

        #for each frame information
        x = x + self.temporal_embedding[:, :number_of_frames]

        x = self.dropout(x)

        # Now the value of x is (batch,384,42,512) but ohhh noooooo transformer can only accept 3d tensors so we have to flatten womp womp
        # basically 384*42 = 16128
        x = x.flatten(start_dim=2,end_dim=3)

        x = self.frame_projection(x)

        # Ohhhh nooo the mask is now also wrong (384) womp womp expand it to match dimensions also flatten it later this is boring
        #expanded_mask = mask.unsqueeze(-1)
        #expanded_mask = expanded_mask.expand(Batch_size, number_of_frames, landmarks)
        #expanded_mask = expanded_mask.flatten(start_dim=1,end_dim=2)

        x = self.transformer(x,src_key_padding_mask=mask)

        x = self.normalize(x)

        # Now the output is (batch,frames x landmarks,features)
        # The transformer has ignore the padded through mask but the dimensions still include fake frames
        # we have perframe predictions but we need to average them to get for all the frames basically a single video or file
        # So we take mean of all frames for which we need to make all the fake frame predictions zero

        # the mask was only sequence or number of frames sized so we expand it so that it matches shape of our output of transformer
        # So we can multiply it and make all the fake frames zero
        # ~ sign just inverts the value basically the transformer required an inverted mask soooooooo :(
        valid_mask = (~mask).unsqueeze(-1)  # (batch, frames,landmarks,embedding)

        x = x * valid_mask
        x = x.sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)

        logits = self.output(x)

        return logits


    