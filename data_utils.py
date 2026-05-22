import pickle
import numpy as np
import torch
from torchvision import transforms
from sklearn.metrics import confusion_matrix
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from collections import Counter
from sklearn import preprocessing
import random
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from collections import defaultdict
from features_extraction.features_util import expand_text_features_to_segments

SCALER_TYPE = {'standard':'preprocessing.StandardScaler()',
               'minmax'  :'preprocessing.MinMaxScaler(feature_range=(0,1))'
              }


class TrainDataset(torch.utils.data.Dataset):
    """
    data : ndarray
        Input data of shape `N x C x H x W`, where `N` is the number of examples
        (segments), C is number of input channels (3 in the case of image), `H` is image height,
        `W` is image width
    target : ndarray
        Labels for segments (note that one utterance might contain more than
        one segments) of shape `(N,)`.
    num_classes :
        Number of classes.
    """
    def __init__(self, data, num_classes=4):
        super(TrainDataset).__init__()
        self.data_spec = data['seg_spec']
        self.data_mfcc = data['seg_mfcc']
        self.data_audio = data['seg_audio']
        self.data_text = data.get('seg_text')  # Text features [N, 768]
        self.seg_utt_id = data.get('seg_utt_id')
        self.seg_label = data['seg_label']
        # self.target = target
        self.n_samples = len(self.seg_label)
        self.num_classes = num_classes

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        sample = {
            'seg_spec': self.data_spec[index],
            'seg_mfcc': self.data_mfcc[index],
            'seg_audio': self.data_audio[index],
            'seg_text': self.data_text[index] if self.data_text is not None else np.zeros(768),
            'seg_label': self.seg_label[index]
            }
        if self.seg_utt_id is not None:
            sample['seg_utt_id'] = int(self.seg_utt_id[index])
        return sample
        
    def get_preds(self, preds):
        """
        Get predictions for all utterances from their segments' prediction.
        This function will accumulate the predictions for each utterance by
        taking the maximum probability along the dimension 0 of all segments
        belonging to that particular utterance.
        """     
        preds = np.argmax(preds, axis=1)
        return preds

        
    def weighted_accuracy(self, predictions):
        """
        Calculate accuracy score given the predictions.

        Parameters
        ----------
        predictions : ndarray
            Model's predictions.

        Returns
        -------
        float
            Accuracy score.

        """
        acc = (self.seg_label == predictions).sum() / self.n_samples
        return acc


    def unweighted_accuracy(self, predictions):
        """
        Calculate unweighted accuracy score given the predictions.

        Parameters
        ----------
        utt_preds : ndarray
            Processed predictions.

        Returns
        -------
        float
            Unweighted Accuracy (UA) score.

        """


        class_acc = 0
        n_classes = 0
        for c in range(self.num_classes):
            class_pred = np.multiply(( self.seg_label == predictions),
                                     ( self.seg_label == c)).sum()
            
            if (self.seg_label == c).sum() > 0:
                 class_pred /= ( self.seg_label == c).sum()
                 n_classes += 1

                 class_acc += class_pred
            
        return class_acc / n_classes



class TestDataset(torch.utils.data.Dataset):
    """
    Holds data for a validation/test set.

    Parameters
    ----------
    data : ndarray
        Input data of shape `N x C x H x W`, where `N` is the number of examples
        (segments), C is number of input channels (3 in the case of image), `H` is image height,
        `W` is image width
    actual_target : ndarray
        Actual target labels (labels for utterances) of shape `(U,)`, where
        `U` is the number of utterances.
    seg_target : ndarray
        Labels for segments (note that one utterance might contain more than
        one segments) of shape `(N,)`.
    num_segs : ndarray
        Array of shape `(U,)` indicating how many segments each utterance
        contains.
    num_classes :
        Number of classes.
    """

    def __init__(self, data, num_classes=4):
        super(TestDataset).__init__()
        # self.data = data
        self.data_spec = data['seg_spec']
        self.data_mfcc = data['seg_mfcc']
        self.data_audio = data['seg_audio']
        self.data_text = data.get('seg_text')  # Text features [N, 768]
        self.seg_utt_id = data.get('seg_utt_id')
        # self.utter_label = data['utter_label']
        # self.seg_label = data['seg_label']
        # self.seg_num = data['seg_num']

        self.target = data['seg_label']
        self.n_samples = len(self.target)
        self.actual_target = data['utter_label']
        self.n_actual_samples = len(self.actual_target)
        self.num_segs = data['seg_num']
        self.num_classes = num_classes


    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        sample = {
            'seg_spec': self.data_spec[index],
            'seg_mfcc': self.data_mfcc[index],
            'seg_audio': self.data_audio[index],
            'seg_text': self.data_text[index] if self.data_text is not None else np.zeros(768),
            'seg_label': self.target[index]#,
            #'utter_label': self.actual_target[index],
            #'seg_num': self.num_segs[index]
            }
        if self.seg_utt_id is not None:
            sample['seg_utt_id'] = int(self.seg_utt_id[index])
        return sample
        # return self.data[index], self.target[index]

    def get_preds(self, seg_preds):
        """
        Get predictions for all utterances from their segments' prediction.
        This function will accumulate the predictions for each utterance by
        taking the maximum probability along the dimension 0 of all segments
        belonging to that particular utterance.
        """
        preds = np.empty(
            shape=(self.n_actual_samples, self.num_classes), dtype="float")

        end = 0
        
        for v in range(self.n_actual_samples):
            start = end
            end = start + self.num_segs[v]
            
            '''
            # remove the last one for long utterances
            if self.num_segs[v] > 1:
                end = end - 1
                
            preds[v] = np.average(seg_preds[start:end], axis=0)
            
            if self.num_segs[v] > 1:
                end = end + 1
            
            
            # choose the most certain one
            tmp_seg = -1
            for seg in range(self.num_segs[v]):
                end_seg = start + seg
                if np.max(seg_preds[end_seg]) - np.min(seg_preds[end_seg]) > tmp_seg:
                    tmp_seg = np.max(seg_preds[end_seg]) - np.min(seg_preds[end_seg])
                    preds[v] = seg_preds[end_seg]
            '''  
            preds[v] = np.average(seg_preds[start:end], axis=0)
                                 
        preds = np.argmax(preds, axis=1)
        return preds


    def weighted_accuracy(self, utt_preds):
        """
        Calculate accuracy score given the predictions.

        Parameters
        ----------
        utt_preds : ndarray
            Processed predictions.

        Returns
        -------
        float
            Accuracy score.

        """

        acc = (self.actual_target == utt_preds).sum() / self.n_actual_samples
        return acc


    def unweighted_accuracy(self, utt_preds):
        """
        Calculate unweighted accuracy score given the predictions.

        Parameters
        ----------
        utt_preds : ndarray
            Processed predictions.

        Returns
        -------
        float
            Unweighted Accuracy (UA) score.

        """
        class_acc = 0
        n_classes = 0
        
        for c in range(self.num_classes):
            class_pred = np.multiply((self.actual_target == utt_preds),
                                     (self.actual_target == c)).sum()

        
            if (self.actual_target == c).sum() > 0:    
                class_pred /= (self.actual_target == c).sum()
                n_classes += 1
                class_acc += class_pred
        
        return class_acc / n_classes

    
    def confusion_matrix_iemocap(self, utt_preds):
        """Compute confusion matrix given the predictions.

        Parameters
        ----------
        utt_preds : ndarray
            Processed predictions.

        """
        conf = confusion_matrix(self.actual_target, utt_preds)
        
        # Make confusion matrix into data frame for readability
        conf_fmt = pd.DataFrame({"ang": conf[:, 0], "sad": conf[:, 1],
                             "hap": conf[:, 2], "neu": conf[:, 3]})
        conf_fmt = conf_fmt.to_string(index=False)
        print(conf_fmt)
        return (conf, conf_fmt)


class SERDataset:
    """
    Wrapper for both `TrainDataset` and `TestDataset`, which loads and pre-process
    speech spectorgrams into `Dataset` objects.
    
    This also assign the dataset into train, validation, test dataset based on IEMOCAP cross-validation
    arrangement. There are 10 speakers in total (5 sessions x  2 speakers per session) and the IDs assigned
    are 1F, 1M, 2F, 2M, 3F, 3M, 4F, 4M, 5F, 5M.

    Parameters
    ----------
    features_data
        Spectrograms extracted using `extract_features.py`, labels
    num_classes
        Number of emotion classes
    val_speaker_id
        ID of speaker to be used as validation in kfold cross-validation
    test_speaker_id
        ID of speaker to be used as test in kfold cross-validation 
    oversample : bool
        Set 'True' to apply random dataset oversampling to balance the classes
        
    """
    def __init__(self, features_data, num_classes = 4,
                val_speaker_id='1M', test_speaker_id='1F', 
                oversample=False):
        
        """
        features_data format: dictionary
            {speaker_id: (data_tot, labels_tot, labels_segs_tot, segs)}

                [0] data_tot: all spectrogram segments, shape =  (N_segment, Channels, Freq., Time)
                [1] labels_tot: label for each utterance
                [2] labels_seg_tot: labels for each segments (each utterance might be split into multiple
                                    segments)
                [3] segs: number of segments for each utterance
        """

        #get training spectrograms
        train_spec_data, train_mfcc_data, train_audio_data, train_seg_labels, train_labels = None, None, None, None, None
        train_text_data = None
        train_seg_utt_ids = None
        train_utt_offset = 0
        for speaker_id in features_data.keys():
            if speaker_id in [val_speaker_id, test_speaker_id]:
                continue
            #Concatenate spectrograms from speakers in training set
            if train_mfcc_data is None:
                train_spec_data = features_data[speaker_id]['seg_spec'].astype(np.float32)
                train_mfcc_data = features_data[speaker_id]['seg_mfcc'].astype(np.float32)
                train_audio_data = features_data[speaker_id]['seg_audio'].astype(np.float32)
            else:
                train_spec_data = np.concatenate((train_spec_data,
                                            features_data[speaker_id]['seg_spec'].astype(np.float32) ),
                                            axis=0)
                train_mfcc_data = np.concatenate((train_mfcc_data,
                                            features_data[speaker_id]['seg_mfcc'].astype(np.float32) ),
                                            axis=0)
                train_audio_data = np.concatenate((train_audio_data,
                                            features_data[speaker_id]['seg_audio'].astype(np.float32) ),
                                            axis=0)

            #Concatenate the corresponding labels
            if train_seg_labels is None:
                train_seg_labels = features_data[speaker_id]['seg_label'].astype(np.int64)
                train_labels = features_data[speaker_id]['utter_label'].astype(np.int64)
            else:
                train_seg_labels = np.concatenate((train_seg_labels,
                                               features_data[speaker_id]['seg_label'].astype(np.int64)),
                                               axis=0)
                train_labels = np.concatenate((train_labels,
                                               features_data[speaker_id]['utter_label'].astype(np.int64)),
                                               axis=0)

            speaker_seg_nums = np.asarray(features_data[speaker_id]['seg_num'], dtype=np.int64)
            speaker_seg_utt_ids = np.repeat(
                np.arange(len(speaker_seg_nums), dtype=np.int64) + train_utt_offset,
                speaker_seg_nums
            )
            if train_seg_utt_ids is None:
                train_seg_utt_ids = speaker_seg_utt_ids
            else:
                train_seg_utt_ids = np.concatenate((train_seg_utt_ids, speaker_seg_utt_ids), axis=0)
            train_utt_offset += len(speaker_seg_nums)

            #Concatenate text features (expand utterance-level to segment-level)
            if 'text_features' in features_data[speaker_id]:
                seg_text = expand_text_features_to_segments(
                    features_data[speaker_id]['text_features'],
                    features_data[speaker_id]['seg_num']
                )
                if train_text_data is None:
                    train_text_data = seg_text.astype(np.float32)
                else:
                    train_text_data = np.concatenate((train_text_data, seg_text.astype(np.float32)), axis=0)
                                             
        self.train_spec_data = train_spec_data
        self.train_mfcc_data = train_mfcc_data
        self.train_audio_data = train_audio_data
        self.train_seg_labels = train_seg_labels
        self.train_labels    = train_labels
        self.train_text_data = train_text_data
        self.train_seg_utt_ids = train_seg_utt_ids
        self.num_classes     = num_classes
        
        #get validation spectrograms
        self.val_spec_data  = features_data[val_speaker_id]['seg_spec'].astype(np.float32)
        self.val_mfcc_data  = features_data[val_speaker_id]['seg_mfcc'].astype(np.float32)
        self.val_audio_data  = features_data[val_speaker_id]['seg_audio'].astype(np.float32)
        self.val_seg_labels = features_data[val_speaker_id]['seg_label'].astype(np.int64)
        self.val_labels     = features_data[val_speaker_id]['utter_label'].astype(np.int64)
        self.val_num_segs   = features_data[val_speaker_id]['seg_num']
        self.val_seg_utt_ids = np.repeat(
            np.arange(len(self.val_num_segs), dtype=np.int64),
            np.asarray(self.val_num_segs, dtype=np.int64)
        )
        if 'text_features' in features_data[val_speaker_id]:
            self.val_text_data = expand_text_features_to_segments(
                features_data[val_speaker_id]['text_features'],
                features_data[val_speaker_id]['seg_num']
            ).astype(np.float32)
        else:
            self.val_text_data = np.zeros((sum(self.val_num_segs), 768), dtype=np.float32)

        #get test spectrograms
        self.test_spec_data  = features_data[test_speaker_id]['seg_spec'].astype(np.float32)
        self.test_mfcc_data  = features_data[test_speaker_id]['seg_mfcc'].astype(np.float32)
        self.test_audio_data  = features_data[test_speaker_id]['seg_audio'].astype(np.float32)
        self.test_seg_labels = features_data[test_speaker_id]['seg_label'].astype(np.int64)
        self.test_labels     = features_data[test_speaker_id]['utter_label'].astype(np.int64)
        self.test_num_segs   = features_data[test_speaker_id]['seg_num']
        self.test_seg_utt_ids = np.repeat(
            np.arange(len(self.test_num_segs), dtype=np.int64),
            np.asarray(self.test_num_segs, dtype=np.int64)
        )
        if 'text_features' in features_data[test_speaker_id]:
            self.test_text_data = expand_text_features_to_segments(
                features_data[test_speaker_id]['text_features'],
                features_data[test_speaker_id]['seg_num']
            ).astype(np.float32)
        else:
            self.test_text_data = np.zeros((sum(self.test_num_segs), 768), dtype=np.float32)
        '''
        # used when training with leave-one-session-out validation strategy
        self.val_spec_data = np.concatenate((self.val_spec_data, self.test_spec_data), axis=0)
        self.val_mfcc_data = np.concatenate((self.val_mfcc_data, self.test_mfcc_data), axis=0)
        self.val_audio_data = np.concatenate((self.val_audio_data, self.test_audio_data), axis=0)
        self.val_seg_labels = np.concatenate((self.val_seg_labels, self.test_seg_labels), axis=0)
        self.val_labels = np.concatenate((self.val_labels, self.test_labels), axis=0)
        self.val_num_segs = np.concatenate((self.val_num_segs, self.test_num_segs), axis=0)
        
        self.test_spec_data  = self.val_spec_data
        self.test_mfcc_data  = self.val_mfcc_data
        self.test_audio_data  = self.val_audio_data
        self.test_seg_labels = self.val_seg_labels
        self.test_labels     = self.val_labels
        self.test_num_segs   = self.val_num_segs
        '''

        #Normalize dataset to the range of [0, 1] suitable as image pixel
        self._normalize('minmax')

        #Random oversampling on training dataset
        if oversample == True:
            print('\nPerform training dataset oversampling')
            datar, labelr = random_oversample(self.train_spec_data, self.train_labels)
            datar, labelr = random_oversample(datar,labelr)
            self.train_spec_data = datar
            self.train_labels = labelr

        
        train_spec_data_shape = self.train_spec_data.shape
        val_spec_data_shape = self.val_spec_data.shape
        test_spec_data_shape = self.test_spec_data.shape

        #convert normalized spectrogram to 3 channel image, apply AlexNet image pre-processing
        self.train_spec_data = self._spec_to_gray(self.train_spec_data)
        self.val_spec_data = self._spec_to_gray(self.val_spec_data)
        self.test_spec_data = self._spec_to_gray(self.test_spec_data)
        self.num_in_ch = 1

        #self.train_data = train_spec_data, train_mfcc_data
        self.train_data = defaultdict()
        self.train_data["seg_spec"] = self.train_spec_data
        self.train_data["seg_mfcc"] = self.train_mfcc_data
        self.train_data["seg_audio"] = self.train_audio_data
        self.train_data["seg_label"] = self.train_seg_labels
        self.train_data["seg_text"] = self.train_text_data if self.train_text_data is not None else np.zeros((len(self.train_seg_labels), 768))
        self.train_data["seg_utt_id"] = self.train_seg_utt_ids
        # self.train_data["utter_label"] = self.train_labels

        #self.val_data = self.val_spec_data, self.val_mfcc_data
        self.val_data = defaultdict()
        self.val_data["seg_spec"] = self.val_spec_data
        self.val_data["seg_mfcc"] = self.val_mfcc_data
        self.val_data["seg_audio"] = self.val_audio_data
        self.val_data["seg_text"] = self.val_text_data
        self.val_data["seg_utt_id"] = self.val_seg_utt_ids
        self.val_data["seg_label"] = self.val_seg_labels
        self.val_data["utter_label"] = self.val_labels
        self.val_data["seg_num"] = self.val_num_segs

        #self.test_data = self.test_spec_data, self.test_mfcc_data
        self.test_data = defaultdict()
        self.test_data["seg_spec"] = self.test_spec_data
        self.test_data["seg_mfcc"] = self.test_mfcc_data
        self.test_data["seg_audio"] = self.test_audio_data
        self.test_data["seg_text"] = self.test_text_data
        self.test_data["seg_utt_id"] = self.test_seg_utt_ids
        self.test_data["seg_label"] = self.test_seg_labels
        self.test_data["utter_label"] = self.test_labels
        self.test_data["seg_num"] = self.test_num_segs
                             
        assert len(self.train_spec_data) == train_spec_data_shape[0]
        assert len(self.val_spec_data) == val_spec_data_shape[0]
        assert len(self.test_spec_data) == test_spec_data_shape[0]

        assert val_spec_data_shape[0] == self.val_seg_labels.shape[0] == sum(self.val_num_segs)
        assert self.val_labels.shape[0] == self.val_num_segs.shape[0]
        assert test_spec_data_shape[0] == self.test_seg_labels.shape[0] == sum(self.test_num_segs)
        assert self.test_labels.shape[0] == self.test_num_segs.shape[0]
        assert self.train_seg_utt_ids.shape[0] == self.train_seg_labels.shape[0]
        assert self.val_seg_utt_ids.shape[0] == self.val_seg_labels.shape[0]
        assert self.test_seg_utt_ids.shape[0] == self.test_seg_labels.shape[0]
        
            
        print('\n<<DATASET>>\n')
        print(f'Val. speaker id : {val_speaker_id}')
        print(f'Test speaker id : {test_speaker_id}')
        print(f'Train data      : {train_spec_data_shape}')
        print(f'Train labels    : {self.train_seg_labels.shape}')
        print(f'Eval. data      : {val_spec_data_shape}')
        print(f'Eval. label     : {self.val_labels.shape}')
        print(f'Eval. seg labels: {self.val_seg_labels.shape}')
        print(f'Eval. num seg   : {self.val_num_segs.shape}')
        print(f'Test data       : {test_spec_data_shape}')
        print(f'Test label      : {self.test_labels.shape}')
        print(f'Test seg labels : {self.test_seg_labels.shape}')
        print(f'Test num seg    : {self.test_num_segs.shape}')
        print('\n')

    
    def _normalize(self, scaling):
        
        '''
        calculate normalization factor from training dataset and apply to
           the whole dataset
        '''
        
        #get data range
        input_range = self._get_data_range()

        #re-arrange array from (N, C, F, T) to (C, -1, F)
        nsegs = self.train_spec_data.shape[0]
        nch   = self.train_spec_data.shape[1]
        nfreq = self.train_spec_data.shape[2]
        ntime = self.train_spec_data.shape[3]
        rearrange = lambda x: x.transpose(1,0,3,2).reshape(nch,-1,nfreq)
        self.train_spec_data = rearrange(self.train_spec_data)
        self.val_spec_data   = rearrange(self.val_spec_data)
        self.test_spec_data  = rearrange(self.test_spec_data)
        
        #scaler type
        scaler = eval(SCALER_TYPE[scaling])

        for ch in range(nch):
            #get scaling values from training data
            scale_values = scaler.fit(self.train_spec_data[ch])
            
            #apply to all
            self.train_spec_data[ch] = scaler.transform(self.train_spec_data[ch])
            self.val_spec_data[ch] = scaler.transform(self.val_spec_data[ch])
            self.test_spec_data[ch] = scaler.transform(self.test_spec_data[ch])
        
        #Shape the data back to (N,C,F,T)
        rearrange = lambda x: x.reshape(nch,-1,ntime,nfreq).transpose(1,0,3,2)
        self.train_spec_data = rearrange(self.train_spec_data)
        self.val_spec_data   = rearrange(self.val_spec_data)
        self.test_spec_data  = rearrange(self.test_spec_data)

        print(f'\nDataset normalized with {scaling} scaler')
        print(f'\tRange before normalization: {input_range}')
        print(f'\tRange after  normalization: {self._get_data_range()}')

    def _get_data_range(self):
        #get data range
        trmin = np.min(self.train_spec_data)
        evmin = np.min(self.val_spec_data)
        tsmin = np.min(self.test_spec_data)
        dmin = np.min(np.array([trmin, evmin, tsmin]))

        trmax = np.max(self.train_spec_data)
        evmax = np.max(self.val_spec_data)
        tsmax = np.max(self.test_spec_data)
        dmax = np.max(np.array([trmax, evmax, tsmax]))
        
        return [dmin, dmax]

    def _spec_to_rgb(self,data):

        """
        Convert normalized spectrogram to pseudo-RGB image based on pyplot color map
            and apply AlexNet image pre-processing
        
        Input: data
                - shape (N,C,H,W) = (num_spectrogram_segments, 1, Freq, Time)
                - data range [0.0, 1.0]
        """

        #AlexNet preprocessing
        alexnet_preprocess = transforms.Compose([
                transforms.Resize(224),
                #transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ]) 

        # Get the color map to convert normalized spectrum to RGB
        cm = plt.get_cmap('jet') #brg #gist_heat #brg #bwr

        #Flip the frequency axis to orientate image upward, remove Channel axis
        data = np.flip(data,axis=2)
        
        data = np.squeeze(data, axis=1) 

        data_tensor = list()

        for i, seg in enumerate(data):
            seg = np.clip(seg, 0.0, 1.0)
            seg_rgb = (cm(seg)[:,:,:3]*255.0).astype(np.uint8)
            
            img = Image.fromarray(seg_rgb, mode='RGB')

            data_tensor.append(alexnet_preprocess(img))
        
        return data_tensor


    def _spec_to_gray(self,data):

        """
        Convert normalized spectrogram to 3-channel gray image (identical data on each channel)
            and apply AlexNet image pre-processing
        
        Input: data
                - shape (N,C,H,W) = (num_spectrogram_segments, 1, Freq, Time)
                - data range [0.0, 1.0]
        """

        #AlexNet preprocessing
        alexnet_preprocess = transforms.Compose([
                transforms.Resize(256),
                #transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ]) 

        #Convert format to uint8, flip the frequency axis to orientate image upward, 
        #   duplicate into 3 channels
        data = np.clip(data,0.0, 1.0)
        data = (data*255.0).astype(np.uint8)
        data = np.flip(data,axis=2)
        data = np.moveaxis(data,1,-1)
        data = np.repeat(data,3,axis=-1)
       
        data_tensor = list()
        for i, seg in enumerate(data):
            img = Image.fromarray(seg, mode='RGB')
            data_tensor.append(alexnet_preprocess(img))
            
        return data_tensor  
    
    def get_train_dataset(self):
        #print(self.train_mfcc_data.shape)
        #print(self.train_seg_labels.shape)
        #print(self.train_labels.shape)
        return TrainDataset(
            self.train_data, num_classes=self.num_classes)
    
    def get_val_dataset(self):
        return TestDataset(
            self.val_data, num_classes=self.num_classes)
    
    def get_test_dataset(self):
        return TestDataset(
            self.test_data, num_classes=self.num_classes)
                       

def random_oversample(data, labels):
    print('\tOversampling method: Random Oversampling')
    ros = RandomOverSampler(random_state=0,sampling_strategy='minority')

    n_samples = data.shape[0]
    fh = data.shape[2]
    fw = data.shape[3]
    n_features= fh*fw

    data = np.squeeze(data,axis=1)
    data = np.reshape(data,(n_samples, n_features))
    data_resampled, label_resampled = ros.fit_resample(data, labels)
    n_samples = data_resampled.shape[0]
    data_resampled = np.reshape(data_resampled,(n_samples,fh,fw))
    data_resampled = np.expand_dims(data_resampled, axis=1)

    return data_resampled, label_resampled


def _merge_speaker_data(features_data, speaker_ids, text_dim=768):
    """Merge per-speaker feature dictionaries into one split dictionary."""
    all_data = defaultdict(list)
    all_text = []

    for speaker_id in speaker_ids:
        if speaker_id not in features_data:
            raise KeyError(f"Speaker {speaker_id} is not present in features_data.")

        data = features_data[speaker_id]
        for key in ['seg_spec', 'seg_mfcc', 'seg_audio', 'seg_label', 'utter_label', 'seg_num']:
            all_data[key].append(data[key])

        n_utterances = len(data['utter_label'])
        if 'text_features' in data:
            text_features = np.asarray(data['text_features'])
            if text_features.shape[0] != n_utterances:
                raise ValueError(
                    f"Speaker {speaker_id} has {text_features.shape[0]} text features "
                    f"but {n_utterances} utterance labels."
                )
        else:
            print(f"[WARN] Speaker {speaker_id} has no text_features; using zero text embeddings.")
            text_features = np.zeros((n_utterances, text_dim), dtype=np.float32)
        all_data['text_features'].append(text_features)

        if 'utt_text' in data:
            utt_text = list(data.get('utt_text', []))
            if len(utt_text) != n_utterances:
                raise ValueError(
                    f"Speaker {speaker_id} has {len(utt_text)} transcripts "
                    f"but {n_utterances} utterances."
                )
            all_text.extend(utt_text)
        else:
            all_text.extend([""] * n_utterances)

    merged = {}
    for key, value in all_data.items():
        merged[key] = np.concatenate(value, axis=0)
    merged['utt_text'] = all_text

    if merged['text_features'].shape[0] != merged['utter_label'].shape[0]:
        raise ValueError("Merged text feature count does not match utterance label count.")
    if merged['seg_spec'].shape[0] != int(np.sum(merged['seg_num'])):
        raise ValueError("Merged segment count does not match sum(seg_num).")

    return merged


def _fit_spec_scalers(spec_data):
    """Fit one MinMaxScaler per spectrogram channel on training data only."""
    nch = spec_data.shape[1]
    nfreq = spec_data.shape[2]
    rearranged = spec_data.transpose(1, 0, 3, 2).reshape(nch, -1, nfreq)

    scalers = []
    for ch in range(nch):
        scaler = preprocessing.MinMaxScaler(feature_range=(0, 1))
        scaler.fit(rearranged[ch])
        scalers.append(scaler)
    return scalers


def _transform_spec_with_scalers(spec_data, scalers):
    """Apply training-set spectrogram scalers to a split."""
    spec_data = spec_data.astype(np.float32, copy=True)
    nch = spec_data.shape[1]
    nfreq = spec_data.shape[2]
    ntime = spec_data.shape[3]
    if nch != len(scalers):
        raise ValueError(f"Expected {len(scalers)} spec channels, got {nch}.")

    rearranged = spec_data.transpose(1, 0, 3, 2).reshape(nch, -1, nfreq)
    for ch, scaler in enumerate(scalers):
        rearranged[ch] = scaler.transform(rearranged[ch])

    return rearranged.reshape(nch, -1, ntime, nfreq).transpose(1, 0, 3, 2)


def _prepare_tau_split_data(split_data, scalers):
    """Normalize and convert spectrograms for the utterance-level TAU model."""
    prepared = dict(split_data)
    spec_data = _transform_spec_with_scalers(prepared['seg_spec'], scalers)
    spec_data = np.clip(spec_data, 0.0, 1.0).astype(np.float32)

    if spec_data.shape[1] == 1:
        spec_data = np.repeat(spec_data, 3, axis=1)
    elif spec_data.shape[1] != 3:
        raise ValueError(f"TAU model expects 1 or 3 spectrogram channels, got {spec_data.shape[1]}.")

    prepared['seg_spec'] = np.flip(spec_data, axis=2).astype(np.float32)
    return prepared


def _report_text_quality(split_name, split_data):
    """Print lightweight diagnostics for utterance-level text features."""
    texts = split_data.get('utt_text', [])
    if texts:
        empty_count = sum(1 for text in texts if not str(text).strip())
        empty_ratio = empty_count / len(texts) * 100
    else:
        empty_count = 0
        empty_ratio = 100.0

    text_features = split_data.get('text_features')
    if text_features is not None and len(text_features) > 1:
        mean_std = float(np.asarray(text_features).std(axis=0).mean())
    else:
        mean_std = 0.0

    print(f"[TEXT] {split_name}: empty={empty_count}/{len(texts)} "
          f"({empty_ratio:.2f}%), feature_mean_std={mean_std:.6f}")


def build_text_audio_datasets(features_data, train_speaker_ids, val_speaker_id,
                              test_speaker_id, max_train_seg_per_utt=8,
                              text_dim=768):
    """Build split-aware A5 datasets with train-only spectrogram scaling."""
    train_data = _merge_speaker_data(features_data, train_speaker_ids, text_dim=text_dim)
    val_data = _merge_speaker_data(features_data, [val_speaker_id], text_dim=text_dim)
    test_data = _merge_speaker_data(features_data, [test_speaker_id], text_dim=text_dim)

    _report_text_quality('train', train_data)
    _report_text_quality('val', val_data)
    _report_text_quality('test', test_data)

    scalers = _fit_spec_scalers(train_data['seg_spec'].astype(np.float32))
    train_data = _prepare_tau_split_data(train_data, scalers)
    val_data = _prepare_tau_split_data(val_data, scalers)
    test_data = _prepare_tau_split_data(test_data, scalers)

    train_dataset = TextAudioUtteranceDataset(
        train_data, max_seg_per_utt=max_train_seg_per_utt, random_sample=True)
    val_dataset = TextAudioUtteranceDataset(
        val_data, max_seg_per_utt=None, random_sample=False)
    test_dataset = TextAudioUtteranceDataset(
        test_data, max_seg_per_utt=None, random_sample=False)

    return train_dataset, val_dataset, test_dataset, scalers


# =============================================================================
# TAU-CA-MSER: Utterance-level Dataset for multimodal training
# =============================================================================

class TextAudioUtteranceDataset(torch.utils.data.Dataset):
    """
    Utterance-level dataset that groups segments per utterance.

    Each __getitem__ returns all segments of one utterance plus its transcript.
    Key design: text is utterance-level, audio is grouped into segments.

    Returns:
        seg_spec:     [K, C, F, T]
        seg_mfcc:     [K, 300, 40]
        seg_audio:    [K, wav_len]
        seg_mask:     [K]  (1 for valid, 0 for padding)
        text_features:[768] pre-extracted BERT features
        label:        int
    """
    def __init__(self, speaker_data, num_classes=4, max_seg_per_utt=None,
                 random_sample=True):
        """
        Args:
            speaker_data: dict with keys 'seg_spec', 'seg_mfcc', 'seg_audio',
                          'seg_label', 'utter_label', 'seg_num',
                          and optionally 'text_features', 'utt_text'.
            max_seg_per_utt: if set, use at most K segments per utterance.
            random_sample: if True, randomly sample segments when truncating;
                           otherwise use the first K segments deterministically.
        """
        super().__init__()
        self.seg_spec = speaker_data['seg_spec'].astype(np.float32)
        self.seg_mfcc = speaker_data['seg_mfcc'].astype(np.float32)
        self.seg_audio = speaker_data['seg_audio'].astype(np.float32)
        self.seg_label = speaker_data['seg_label'].astype(np.int64)
        self.utter_label = speaker_data['utter_label'].astype(np.int64)
        self.seg_num = speaker_data['seg_num'].astype(np.int64)

        self.text_features = speaker_data.get('text_features')
        if self.text_features is not None:
            self.text_features = self.text_features.astype(np.float32)

        self.max_seg_per_utt = max_seg_per_utt
        self.random_sample = random_sample
        self.num_classes = num_classes

        # Build utterance index: seg_start[i]:seg_end[i] = segments for utterance i
        self.utter_seg_start = []
        self.utter_seg_end = []
        start = 0
        for n in self.seg_num:
            self.utter_seg_start.append(start)
            self.utter_seg_end.append(start + int(n))
            start += int(n)
        self.n_utterances = len(self.seg_num)
        if self.text_features is not None and self.text_features.shape[0] != self.n_utterances:
            raise ValueError("text_features must be utterance-level and match seg_num length.")

    def __len__(self):
        return self.n_utterances

    def __getitem__(self, index):
        start = self.utter_seg_start[index]
        end = self.utter_seg_end[index]
        K = end - start

        # Optionally sample a subset of segments (for training memory control)
        if self.max_seg_per_utt is not None and K > self.max_seg_per_utt:
            if self.random_sample:
                indices = np.random.choice(K, self.max_seg_per_utt, replace=False)
                indices = sorted(indices)
            else:
                indices = list(range(self.max_seg_per_utt))
        else:
            indices = list(range(K))

        actual_K = len(indices)
        seg_indices = [start + i for i in indices]

        seg_spec = self.seg_spec[seg_indices]
        seg_mfcc = self.seg_mfcc[seg_indices]
        seg_audio = self.seg_audio[seg_indices]
        seg_mask = np.ones(actual_K, dtype=np.float32)

        label = self.utter_label[index]
        text_feat = self.text_features[index] if self.text_features is not None else np.zeros(768, dtype=np.float32)

        return {
            'seg_spec': seg_spec,
            'seg_mfcc': seg_mfcc,
            'seg_audio': seg_audio,
            'seg_mask': seg_mask,
            'text_features': text_feat,
            'label': int(label)
        }

    def get_preds(self, preds):
        """Utterance-level predictions are already per-utterance."""
        return np.argmax(preds, axis=1)

    def weighted_accuracy(self, predictions):
        acc = (self.utter_label == predictions).sum() / self.n_utterances
        return acc

    def unweighted_accuracy(self, predictions):
        class_acc = 0
        n_classes = 0
        for c in range(self.num_classes):
            class_pred = np.multiply((self.utter_label == predictions),
                                     (self.utter_label == c)).sum()
            if (self.utter_label == c).sum() > 0:
                class_pred /= (self.utter_label == c).sum()
                n_classes += 1
                class_acc += class_pred
        return class_acc / n_classes

    def confusion_matrix_iemocap(self, utt_preds):
        conf = confusion_matrix(self.utter_label, utt_preds)
        conf_fmt = pd.DataFrame({"ang": conf[:, 0], "sad": conf[:, 1],
                             "hap": conf[:, 2], "neu": conf[:, 3]})
        conf_fmt = conf_fmt.to_string(index=False)
        print(conf_fmt)
        return (conf, conf_fmt)


def text_audio_collate_fn(batch):
    """
    Collate function for TextAudioUtteranceDataset.
    Pads segments within each utterance to K_max in the batch.
    """
    B = len(batch)

    # Find max K in batch
    K_list = [item['seg_spec'].shape[0] for item in batch]
    K_max = max(K_list)

    C = batch[0]['seg_spec'].shape[1] if len(batch[0]['seg_spec'].shape) > 1 else 1
    F = batch[0]['seg_spec'].shape[-2] if len(batch[0]['seg_spec'].shape) > 1 else batch[0]['seg_spec'].shape[1]
    T = batch[0]['seg_spec'].shape[-1]
    T_mfcc = batch[0]['seg_mfcc'].shape[-2]
    D_mfcc = batch[0]['seg_mfcc'].shape[-1]
    wav_len = batch[0]['seg_audio'].shape[-1]
    D_text = batch[0]['text_features'].shape[-1]

    # Pre-allocate padded tensors
    seg_spec = torch.zeros(B, K_max, C, F, T)
    seg_mfcc = torch.zeros(B, K_max, T_mfcc, D_mfcc)
    seg_audio = torch.zeros(B, K_max, wav_len)
    seg_mask = torch.zeros(B, K_max)
    text_features = torch.zeros(B, D_text)
    labels = torch.zeros(B, dtype=torch.long)

    for i, item in enumerate(batch):
        K = item['seg_spec'].shape[0]
        seg_spec[i, :K] = torch.as_tensor(item['seg_spec'])
        seg_mfcc[i, :K] = torch.as_tensor(item['seg_mfcc'])
        seg_audio[i, :K] = torch.as_tensor(item['seg_audio'])
        seg_mask[i, :K] = torch.as_tensor(item['seg_mask'])
        text_features[i] = torch.as_tensor(item['text_features'])
        labels[i] = item['label']

    return {
        'seg_spec': seg_spec,
        'seg_mfcc': seg_mfcc,
        'seg_audio': seg_audio,
        'seg_mask': seg_mask,
        'text_features': text_features,
        'label': labels
    }
