import torch.optim as optim
import os
import torch
import time

import numpy as np

from . import utils

############################################
#   Training the network
############################################


def getStratifiedCoords2D(numPix, shape):
    '''
    Produce a list of approx. 'numPix' random coordinate, sampled from 'shape' using startified sampling.
    '''
    box_size = int(np.round(np.sqrt(shape[0] * shape[1] / numPix)))
    coords = []
    box_count_y = int(np.ceil(shape[0] / box_size))
    box_count_x = int(np.ceil(shape[1] / box_size))
    for i in range(box_count_y):
        for j in range(box_count_x):
            y = np.random.randint(0, box_size)
            x = np.random.randint(0, box_size)
            y = int(i * box_size + y)
            x = int(j * box_size + x)
            if (y < shape[0] and x < shape[1]):
                coords.append((y, x))
    return coords


def randomCropFRI(data, size, numPix, supervised=False, counter=None, augment=True, bounds=None, structSpan=0):
    '''
    Crop a patch from the next image in the dataset.
    The patches are augmented by randomly deciding to mirror them and/or rotating them by multiples of 90 degrees.
    
    Parameters
    ----------
    data: numpy array or list
        your dataset, should be a stack of 2D images, i.e. a 3D numpy array,
        or a list of 2D images, which can have different shapes
    size: int
        witdth and height of the patch
    numPix: int
        The number of pixels that is to be manipulated/masked N2V style.
    dataClean(optinal): numpy array 
        This dataset could hold your target data e.g. clean images.
        If it is not provided the function will use the image from 'data' N2V style
    counter (optinal): int
        the index of the next image to be used. 
        If not set, a random image will be used.
    augment: bool
        should the patches be randomy flipped and rotated?
    bounds (optional): numpy array
        [n_images, 2] array of the (min, max) intensity bounds of each image in 'data'.
        It is shuffled along with 'data'.
    structSpan: int
        Width of the Structured N2V row mask, see 'randomCrop'.
    
    Returns
    ----------
    imgOut: numpy array 
        Cropped patch from training data
    imgOutC: numpy array
        Cropped target patch. If dataClean was provided it is used as source.
        Otherwise its generated N2V style from the training set
    mask: numpy array
        An image holding marking which pixels should be used to calculate gradients (value 1) and which not (value 0)
    counter: int
        The updated counter parameter, it is increased by one.
        When the counter reaches the end of the dataset, it is reset to zero and the dataset is shuffled.
    imgBounds: numpy array or None
        The (min, max) bounds of the image the patch was cropped from, if 'bounds' was given.
    '''
    
    if counter is None:
        index=np.random.randint(0, len(data))
    else:
        if counter>=len(data):
            counter=0
            # Shuffle the bounds with the same permutation as the data
            state=np.random.get_state()
            np.random.shuffle(data)
            if bounds is not None:
                np.random.set_state(state)
                np.random.shuffle(bounds)
        index=counter
        counter+=1

    if supervised:
        img=data[index,...,0]
        imgClean=data[index,...,1]
        manipulate=False
    else:
        img=data[index]
        imgClean=img
        manipulate=True
        
    imgOut, imgOutC, mask = randomCrop(img, size, numPix,
                                      imgClean=imgClean,
                                      augment=augment,
                                      manipulate = manipulate,
                                      structSpan = structSpan )
    
    imgBounds = None if bounds is None else bounds[index]
    return imgOut, imgOutC, mask, counter, imgBounds

def randomCrop(img, size, numPix, imgClean=None, augment=True, manipulate=True, structSpan=0):
    '''
    Cuts out a random crop from an image.
    Manipulates pixels in the image (N2V style) and produces the corresponding mask of manipulated pixels.
    Patches are augmented by randomly deciding to mirror them and/or rotating them by multiples of 90 degrees.
    
    Parameters
    ----------
    img: numpy array
        your dataset, should be a 2D image
    size: int
        witdth and height of the patch
    numPix: int
        The number of pixels that is to be manipulated/masked N2V style.
    dataClean(optinal): numpy array 
        This dataset could hold your target data e.g. clean images.
        If it is not provided the function will use the image from 'data' N2V style
    augment: bool
        should the patches be randomy flipped and rotated?
    structSpan: int
        Width of the Structured N2V row mask. If > 1, the pixels within structSpan//2 of each
        manipulated pixel along its row (axis 1) are replaced with values drawn uniformly
        between the patch's minimum and maximum, as in CAREamics. The value replacing the
        manipulated pixel is never taken from these pixels.
        The mask is applied before augmentation, so it stays aligned with the rows of 'img'.
        
    Returns
    ----------    
    imgOut: numpy array 
        Cropped patch from training data with pixels manipulated N2V style.
    imgOutC: numpy array
        Cropped target patch. Pixels have not been manipulated.
    mask: numpy array
        An image marking which pixels have been manipulated (value 1) and which not (value 0).
        In N2V or PN2V only these pixels should be used to calculate gradients.
    '''
    
    assert img.shape[0] >= size
    assert img.shape[1] >= size

    x = np.random.randint(0, img.shape[1] - size + 1)
    y = np.random.randint(0, img.shape[0] - size + 1)

    # float32, so integer data can hold the Structured N2V mask's random values
    imgOut = img[y:y+size, x:x+size].astype(np.float32)
    imgOutC= imgClean[y:y+size, x:x+size].astype(np.float32)
    
    maxA=imgOut.shape[1]-1
    maxB=imgOut.shape[0]-1
    
    if manipulate:
        mask=np.zeros(imgOut.shape)
        hotPixels=getStratifiedCoords2D(numPix,imgOut.shape)
        # Replacements are drawn from the unmanipulated patch, so a pixel can't receive a value
        # that another manipulated pixel took from within its Structured N2V mask
        imgIn=imgOut.copy()
        for p in hotPixels:
            a,b=p[1],p[0]

            roiMinA=max(a-2,0)
            roiMaxA=min(a+3,maxA)
            roiMinB=max(b-2,0)
            roiMaxB=min(b+3,maxB)
            roi=imgIn[roiMinB:roiMaxB,roiMinA:roiMaxA]
            # Position of the manipulated pixel in the roi, which is cut off at the patch's borders
            a_c = a-roiMinA
            b_c = b-roiMinB
            a_ = a_c
            b_ = b_c
            # Don't replace the pixel with itself, or with a pixel the Structured N2V mask covers
            while b_==b_c and abs(a_-a_c)<=structSpan//2:
                a_ = np.random.randint(0, roi.shape[1] )
                b_ = np.random.randint(0, roi.shape[0] )

            repl=roi[b_,a_]
            imgOut[b,a]=repl
            mask[b,a]=1.0

        if structSpan > 1:
            patchMin, patchMax = imgOut.min(), imgOut.max()
            for p in hotPixels:
                a,b=p[1],p[0]
                for d in range(-(structSpan//2), structSpan//2+1):
                    if d != 0 and 0 <= a+d < imgOut.shape[1]:
                        imgOut[b,a+d]=np.random.uniform(patchMin, patchMax)
    else:
        mask=np.ones(imgOut.shape)

    if augment:
        rot=np.random.randint(0,4)
        imgOut=np.array(np.rot90(imgOut,rot))
        imgOutC=np.array(np.rot90(imgOutC,rot))
        mask=np.array(np.rot90(mask,rot))
        if np.random.choice((True,False)):
            imgOut=np.array(np.flip(imgOut))
            imgOutC=np.array(np.flip(imgOutC))
            mask=np.array(np.flip(mask))


    return imgOut, imgOutC, mask


def trainingPred(my_train_data, net, dataCounter, size, bs, numPix, device, augment=True, supervised=True, bounds=None, structSpan=0):
    '''
    This function will assemble a minibatch and process it using the a network.
    
    Parameters
    ----------
    my_train_data: numpy array
        Your training dataset, should be a stack of 2D images, i.e. a 3D numpy array
    net: a pytorch model
        the network we want to use
    dataCounter: int
        The index of the next image to be used. 
    size: int
        Witdth and height of the training patches that are to be used.
    bs: int 
        The batch size.
    numPix: int
        The number of pixels that is to be manipulated/masked N2V style.
    augment: bool
        should the patches be randomy flipped and rotated?
    bounds (optional): numpy array
        [n_images, 2] array of the (min, max) intensity bounds of each image.
    structSpan: int
        Width of the Structured N2V row mask, see 'randomCrop'.
    Returns
    ----------
    samples: pytorch tensor
        The output of the network
    labels: pytorch tensor
        This is the tensor that was is used a target.
        It holds the raw unmanipulated patches.
    masks: pytorch tensor
        A tensor marking which pixels have been manipulated (value 1) and which not (value 0).
        In N2V or PN2V only these pixels should be used to calculate gradients.
    patchBounds: pytorch tensor or None
        [bs, 2] tensor of the (min, max) bounds of each patch's image, if 'bounds' was given.
    dataCounter: int
        The updated counter parameter, it is increased by one.
        When the counter reaches the end of the dataset, it is reset to zero and the dataset is shuffled.
    '''
    
    # Init Variables
    inputs= torch.zeros(bs,1,size,size)
    labels= torch.zeros(bs,size,size)
    masks= torch.zeros(bs,size,size)
    patchBounds= None if bounds is None else torch.zeros(bs,2)
   

    # Assemble mini batch
    for j in range(bs):
        im,l,m, dataCounter, b=randomCropFRI(my_train_data,
                                          size,
                                          numPix,
                                          counter=dataCounter,
                                          augment=augment,
                                          supervised=supervised,
                                          bounds=bounds,
                                          structSpan=structSpan)
        inputs[j,:,:,:]=utils.imgToTensor(im)
        labels[j,:,:]=utils.imgToTensor(l)
        masks[j,:,:]=utils.imgToTensor(m)
        if b is not None:
            patchBounds[j]=torch.from_numpy(np.asarray(b, dtype=np.float32))

    # Move to GPU
    inputs_raw, labels, masks= inputs.to(device), labels.to(device), masks.to(device)
    if patchBounds is not None:
        patchBounds = patchBounds.to(device)

    # Move normalization parameter to GPU
    stdTorch=torch.Tensor(np.array(net.std)).to(device)
    meanTorch=torch.Tensor(np.array(net.mean)).to(device)
    
    # Forward step
    outputs = net((inputs_raw-meanTorch)/stdTorch) * 10.0 #We found that this factor can speed up training
    samples=(outputs).permute(1, 0, 2, 3)
    
    # Denormalize
    samples = utils.denormalize(samples, meanTorch, stdTorch)
    
    return samples, labels, masks, patchBounds, dataCounter

def lossFunctionN2V(samples, labels, masks):
    '''
    The loss function as described in Eq. 7 of the paper.
    '''
        
    errors=(labels-torch.mean(samples,dim=0))**2

    # Average over pixels and batch
    loss= torch.sum( errors *masks  ) /torch.sum(masks)
    return loss

def lossFunctionPN2V(samples, labels, masks, noiseModel, bounds=None):
    '''
    The loss function as described in Eq. 7 of the paper.
    Computed in log space, and only at the masked pixels.
    '''
    masked = masks.bool()
    samples = samples[:, masked]
    labels = labels[masked]
    if bounds is not None:
        # [bs, 2] -> the bounds of each masked pixel
        minBound = bounds[:, 0, None, None].expand(masks.shape)[masked]
        maxBound = bounds[:, 1, None, None].expand(masks.shape)[masked]
    else:
        minBound = maxBound = None

    logLikelihoods=noiseModel.log_likelihood(labels, samples, minBound, maxBound, dequantise=True)
    # log of the likelihood averaged over samples
    logLikelihoodsAvg=torch.logsumexp(logLikelihoods, dim=0) - np.log(samples.shape[0])

    # Average over pixels and batch
    loss= -torch.mean(logLikelihoodsAvg)
    return loss


def lossFunction(samples, labels, masks, noiseModel, pn2v, std=None, bounds=None):
    if pn2v:
        return lossFunctionPN2V(samples, labels, masks, noiseModel, bounds)
    else:
        return lossFunctionN2V(samples, labels, masks)/(std**2)



def trainNetwork(net, trainData, valData, noiseModel, postfix, device,
                 directory='.',
                 numOfEpochs=200, stepsPerEpoch=50,
                 batchSize=4, patchSize=100, learningRate=0.0001,
                 numMaskedPixels=100*100/32.0, 
                 virtualBatchSize=20, valSize=20,
                 augment=True,
                 supervised=False,
                 trainBounds=None, valBounds=None,
                 structSpan=0
                 ):
    '''
    Train a network using PN2V
    
    Parameters
    ----------
    net: 
        The network we want to train.
        The number of output channels determines the number of samples that are predicted.
    trainData: numpy array or list
        Our training data. A 3D array that is interpreted as a stack of 2D images,
        or a list of 2D images, which can have different shapes.
    valData: numpy array or list
        Our validation data, like 'trainData'.
    noiseModel: NoiseModel
        The noise model we will use during training.
    postfix: string
        This identifier is attached to the names of the files that will be saved during training.
    device: 
        The device we are using, e.g. a GPU or CPU
    directory: string
        The directory all files will be saved to.
    numOfEpochs: int
        Number of training epochs.
    stepsPerEpoch: int
        Number of gradient steps per epoch.
    batchSize: int
        The batch size, i.e. the number of patches processed simultainasly on the GPU.
    patchSize: int
        The width and height of the square training patches.
    learningRate: float
        The learning rate.
    numMaskedPixels: int
        The number of pixels that is to be manipulated/masked N2V style in every training patch.
    virtualBatchSize: int
        The number of batches that are processed before a gradient step is performed.
    valSize: int
        The number of validation patches processed after each epoch.
    augment: bool
        should the patches be randomy flipped and rotated? 
    trainBounds, valBounds (optional): numpy array
        [n_images, 2] arrays of the (min, max) intensity bounds of each image in 'trainData' and 'valData',
        for noise models that need them.
    structSpan: int
        Width of the Structured N2V row mask, see 'randomCrop'. 0 for N2V masking.
    
        
    Returns
    ----------    
    trainHist: numpy array 
        A numpy array containing the avg. training loss of each epoch.
    valHist: numpy array
        A numpy array containing the avg. validation loss after each epoch.
    '''
        
    # Calculate mean and std of data.
    # Everything that is processed by the net will be normalized and denormalized using these numbers.
    # One image at a time, rather than concatenating, which would copy the data
    images=[*trainData, *valData]
    n=sum(im.size for im in images)
    net.mean=sum(np.sum(im,dtype=np.float64) for im in images)/n
    net.std=np.sqrt(sum(np.sum((im.astype(np.float64)-net.mean)**2) for im in images)/n)
    
    net.to(device)
    
    optimizer = optim.Adam(net.parameters(), lr=learningRate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)

    running_loss = 0.0
    stepCounter=0
    dataCounter=0

    trainHist=[]
    valHist=[]
        
    pn2v= (noiseModel is not None) and (not supervised)
    
    print("Start training")
    start = time.time()
    while stepCounter / stepsPerEpoch < numOfEpochs:  # loop over the dataset multiple times

        losses=[]
        optimizer.zero_grad()
        stepCounter+=1

        # Loop over our virtual batch
        for a in range (virtualBatchSize):
            outputs, labels, masks, bounds, dataCounter = trainingPred(trainData,
                                                               net,
                                                               dataCounter,
                                                               patchSize, 
                                                               batchSize,
                                                               numMaskedPixels,
                                                               device,
                                                               augment = augment,
                                                               supervised = supervised,
                                                               bounds = trainBounds,
                                                               structSpan = structSpan)
            loss=lossFunction(outputs, labels, masks, noiseModel, pn2v, net.std, bounds)
            loss.backward()
            running_loss += loss.item()
            losses.append(loss.item())

        optimizer.step()

        if stepCounter % 100 == 9:
            utils.printNow(f"Finished step {stepCounter}/{stepsPerEpoch}")

        # We have reached the end of an epoch
        if stepCounter % stepsPerEpoch == stepsPerEpoch-1:
            running_loss=(np.mean(losses))
            losses=np.array(losses)
            utils.printNow("Epoch "+str(int(stepCounter / stepsPerEpoch))+" finished")
            utils.printNow("avg. loss: "+str(np.mean(losses))+"+-(2SEM)"+str(2.0*np.std(losses)/np.sqrt(losses.size)))

            # timing
            end = time.time()
            t_epoch = (end- start) / 60 # in min
            utils.printNow("Epoch time: "+str(t_epoch)+" min")
            start = end

            trainHist.append(np.mean(losses))
            losses=[]
            torch.save(net,os.path.join(directory,"last_"+postfix+".net"))

            valCounter=0
            net.train(False)
            losses=[]
            for i in range(valSize):
                outputs, labels, masks, bounds, valCounter = trainingPred(valData,
                                                                  net,
                                                                  valCounter,
                                                                  patchSize, 
                                                                  batchSize,
                                                                  numMaskedPixels,
                                                                  device,
                                                                  augment = augment,
                                                                  supervised = supervised,
                                                                  bounds = valBounds,
                                                                  structSpan = structSpan)
                loss=lossFunction(outputs, labels, masks, noiseModel, pn2v, net.std, bounds)
                losses.append(loss.item())
            net.train(True)
            avgValLoss=np.mean(losses)
            if len(valHist)==0 or avgValLoss < np.min(np.array(valHist)):
                torch.save(net,os.path.join(directory,"best_"+postfix+".net"))
            valHist.append(avgValLoss)
            scheduler.step(avgValLoss)
            epoch= (stepCounter / stepsPerEpoch)
            np.save(os.path.join(directory,"history"+postfix+".npy"), (np.array( [np.arange(epoch),trainHist,valHist ] ) ) )


    utils.printNow('Finished Training')
    return trainHist, valHist
