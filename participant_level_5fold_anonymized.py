# -*- coding: utf-8 -*-
"""Participant-level ResNet-50 five-fold cross-validation + OOF prediction.
Place this script and score.csv in a project directory; place ZIP archives in dataset/.
Run: python participant_level_5fold_anonymized.py
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import csv, re, json, random, zipfile, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ReduceLROnPlateau, ModelCheckpoint, CSVLogger
from tensorflow.keras.preprocessing.image import ImageDataGenerator

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / 'dataset'
ZIPS = [DATASET / 'training_images.zip', DATASET / 'validation_images.zip']
SCORE_FILE = ROOT / 'score.csv'
OUT = ROOT / 'results_5fold'
CACHE = OUT / 'images_cache'
SEED, FOLDS, EPOCHS, BATCH, SIZE = 42, 5, 50, 32, 256
EXPECTED_IMAGES, EXPECTED_SUBJECTS = 4935, 100
# True: score.csv row 1 corresponds to subject 001 (as required by the dataset layout).
# If original CSV has a header or index column, adapt load_scores before running.


def scores_from_csv():
    if not SCORE_FILE.exists():
        raise FileNotFoundError(f'Missing {SCORE_FILE}: place 100 scores in subject order 001..100')
    values = []
    with SCORE_FILE.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.reader(f):
            if not row or not any(cell.strip() for cell in row):
                continue
            if len(row) != 1:
                raise ValueError('score.csv must have exactly one numeric column, no header')
            values.append(float(row[0]))
    if len(values) != 100 or not np.isfinite(values).all():
        raise ValueError(f'score.csv must have exactly 100 finite scores; found {len(values)}')
    return {f'{i+1:03d}': v for i, v in enumerate(values)}


def prepare_images(scores):
    CACHE.mkdir(parents=True, exist_ok=True)
    records, seen, digests = [], set(), {}
    for zp in ZIPS:
        if not zp.exists():
            raise FileNotFoundError(zp)
        with zipfile.ZipFile(zp) as z:
            for item in z.infolist():
                if item.is_dir() or Path(item.filename).suffix.lower() not in ('.jpg','.jpeg','.png'):
                    continue
                filename = Path(item.filename).name
                match = re.fullmatch(r'(\d{3})_(\d+)\.(?:jpg|jpeg|png)', filename, re.I)
                if not match:
                    raise ValueError(f'Unexpected filename in {zp.name}: {item.filename}')
                sid = match.group(1)
                if sid not in scores:
                    raise ValueError(f'Unknown subject: {filename}')
                key = filename.lower()
                if key in seen:
                    raise ValueError(f'Duplicate image filename: {filename}')
                seen.add(key)
                raw = z.read(item)
                digest = hashlib.sha256(raw).hexdigest()
                if digest in digests:
                    raise ValueError(f'Identical image content: {filename} and {digests[digest]}')
                digests[digest] = filename
                # Convert once to RGB PNG cache for reliable random access.
                dest = CACHE / (Path(filename).stem + '.png')
                with Image.open(__import__('io').BytesIO(raw)) as im:
                    im.convert('RGB').resize((SIZE,SIZE)).save(dest)
                records.append({'subject_id':sid,'filename':filename,'path':str(dest),
                                'source_zip':zp.name,'score':scores[sid]})
    frame = pd.DataFrame(records).sort_values(['subject_id','filename']).reset_index(drop=True)
    if len(frame) != EXPECTED_IMAGES or frame.subject_id.nunique() != EXPECTED_SUBJECTS:
        raise ValueError(f'Expected {EXPECTED_IMAGES} images/{EXPECTED_SUBJECTS} subjects; got {len(frame)}/{frame.subject_id.nunique()}')
    for sid, n in frame.groupby('subject_id').size().items():
        if n < 1:
            raise ValueError(f'No images for {sid}')
    print('Input ZIP image counts:', frame.groupby('source_zip').size().to_dict(), flush=True)
    frame.drop(columns='path').to_csv(OUT/'image_inventory.csv',index=False,encoding='utf-8-sig')
    return frame


class ImageSequence(tf.keras.utils.Sequence):
    def __init__(self, frame, training=False, seed=42):
        super().__init__()
        self.frame=frame.reset_index(drop=True)
        self.training=training
        self.rng=np.random.default_rng(seed)
        self.indices=np.arange(len(frame))
        self.augment=ImageDataGenerator(width_shift_range=0.1,height_shift_range=0.1,
                                         horizontal_flip=True,vertical_flip=False) if training else None
        self.on_epoch_end()
    def __len__(self):
        return (len(self.frame)+BATCH-1)//BATCH
    def on_epoch_end(self):
        if self.training: self.rng.shuffle(self.indices)
    def __getitem__(self, idx):
        indices=self.indices[idx*BATCH:(idx+1)*BATCH]
        x=np.empty((len(indices),SIZE,SIZE,3),dtype=np.float32)
        y=np.empty((len(indices),1),dtype=np.float32)
        for j,k in enumerate(indices):
            row=self.frame.iloc[int(k)]
            with Image.open(row['path']) as im:
                arr=np.asarray(im.convert('RGB'),dtype=np.float32)/255.0
            if self.training:
                arr=self.augment.random_transform(arr,seed=int(self.rng.integers(1,2**31-1)))
            x[j]=arr
            y[j,0]=row['score']
        return x,y


def original_loss(y_true,y_pred):
    # Original expression: scalar-output per-image absolute error (not dataset RMSE).
    return tf.sqrt(tf.reduce_mean(tf.square(y_pred-y_true),axis=-1))


def make_model():
    base=ResNet50(include_top=False,weights='imagenet',input_shape=(SIZE,SIZE,3))
    x=GlobalAveragePooling2D()(base.output)
    x=Dense(1024,activation='relu')(x)
    model=Model(base.input,Dense(1)(x))
    # Preserve the original training script layer-index logic, including index 122 untouched.
    for layer in model.layers[:122]:
        layer.trainable=False
        if layer.name.startswith('batch_normalization') or layer.name.endswith('bn'):
            layer.trainable=True
    for layer in model.layers[123:]:
        layer.trainable=True
    model.compile(optimizer=tf.keras.optimizers.Adam(),loss=original_loss)
    return model


def metrics(actual,pred):
    return {'R2_sklearn':float(r2_score(actual,pred)),
            'MAE':float(mean_absolute_error(actual,pred)),
            'RMSE':float(np.sqrt(mean_squared_error(actual,pred))),
            'Excel_RSQ_corr_squared':float(np.corrcoef(actual,pred)[0,1]**2)}


def run_scenario(frame, n_train):
    global OUT
    OUT = ROOT / 'results_5fold' / f'train_{n_train}_val_{80-n_train}_test_20'
    OUT.mkdir(parents=True,exist_ok=True)
    random.seed(SEED);np.random.seed(SEED);tf.keras.utils.set_random_seed(SEED)
    subjects=np.array(sorted(frame.subject_id.unique()))
    splits=KFold(n_splits=FOLDS,shuffle=True,random_state=SEED)
    fold_metrics=[];oof_subjects=[];oof_images=[];assignments=[]
    for fold,(development,test_idx) in enumerate(splits.split(subjects),start=1):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED+fold)
        dev_ids=subjects[development];test_ids=subjects[test_idx]
        train_ids,val_ids=train_test_split(dev_ids,train_size=n_train,shuffle=True,random_state=SEED+fold)
        assert len(train_ids)==n_train and len(val_ids)==80-n_train and len(test_ids)==20
        assert len(set(train_ids)&set(val_ids))==0 and len(set(train_ids)&set(test_ids))==0 and len(set(val_ids)&set(test_ids))==0
        for split,ids in [('Train',train_ids),('Validation',val_ids),('Test',test_ids)]:
            assignments.extend({'fold':fold,'subject_id':sid,'split':split} for sid in ids)
        train=frame[frame.subject_id.isin(train_ids)]
        val=frame[frame.subject_id.isin(val_ids)]
        test=frame[frame.subject_id.isin(test_ids)].sort_values(['subject_id','filename']).reset_index(drop=True)
        folder=OUT/f'fold_{fold}';folder.mkdir(exist_ok=True)
        print(f'Fold {fold}: train {len(train)} images/{n_train} subjects; validation {len(val)}/{80-n_train}; test {len(test)}/20',flush=True)
        model=make_model()
        pd.DataFrame([{'index':i,'layer':layer.name,'trainable':layer.trainable}
                      for i,layer in enumerate(model.layers)]).to_csv(folder/'trainable_layers.csv',index=False)
        best=folder/'best.weights.h5'
        history=model.fit(ImageSequence(train,training=True,seed=SEED+fold),
            validation_data=ImageSequence(val),epochs=EPOCHS,verbose=1,
            callbacks=[ReduceLROnPlateau(monitor='val_loss',factor=0.1,patience=3,verbose=1),
                       ModelCheckpoint(str(best),monitor='val_loss',save_best_only=True,save_weights_only=True,verbose=1),
                       CSVLogger(str(folder/'training_history.csv'))])
        model.load_weights(str(best))
        predictions=model.predict(ImageSequence(test),verbose=1).reshape(-1)
        patches=test[['subject_id','filename','score']].copy()
        patches['prediction']=predictions;patches['fold']=fold
        patches.to_csv(folder/'test_image_predictions.csv',index=False,encoding='utf-8-sig')
        oof_images.append(patches)
        agg=patches.groupby('subject_id',as_index=False).agg(actual=('score','first'),
                  predicted=('prediction','median'),n_images=('prediction','size'))
        agg['fold']=fold
        # One ground-truth score per participant: subject-level error measures.
        agg['error_pred_minus_actual']=agg['predicted']-agg['actual']
        agg['absolute_error']=agg['error_pred_minus_actual'].abs()
        agg['squared_error']=agg['error_pred_minus_actual']**2
        patch_stats=patches.groupby('subject_id',as_index=False).agg(
            prediction_mean=('prediction','mean'),
            prediction_std=('prediction','std'),
            prediction_min=('prediction','min'),
            prediction_max=('prediction','max'),
            patch_MAE=('prediction',lambda v: float(np.mean(np.abs(v-patches.loc[v.index,'score'])))),
            patch_RMSE=('prediction',lambda v: float(np.sqrt(np.mean((v-patches.loc[v.index,'score'])**2)))))
        agg=agg.merge(patch_stats,on='subject_id',validate='one_to_one')
        agg.to_csv(folder/'test_subject_predictions.csv',index=False,encoding='utf-8-sig')
        oof_subjects.append(agg)
        fold_metrics.append({'fold':fold,'n_train_subjects':n_train,'n_val_subjects':80-n_train,
                             'n_test_subjects':20,**metrics(agg.actual,agg.predicted)})
        del model
    oof=pd.concat(oof_subjects).sort_values('subject_id').reset_index(drop=True)
    if len(oof)!=100 or oof.subject_id.nunique()!=100:
        raise RuntimeError('OOF must contain each of 100 subjects exactly once')
    oof.to_csv(OUT/'OOF_subject_predictions.csv',index=False,encoding='utf-8-sig')
    pd.concat(oof_images).to_csv(OUT/'OOF_image_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(assignments).to_csv(OUT/'fold_assignments.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(fold_metrics).to_csv(OUT/'fold_metrics.csv',index=False,encoding='utf-8-sig')
    overall=metrics(oof.actual,oof.predicted)
    pd.DataFrame([{'Scope':'Pooled OOF, 100 subjects',**overall}]).to_csv(OUT/'OOF_metrics.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(6,6))
    ax.scatter(oof.actual,oof.predicted,alpha=0.75)
    lo=min(oof.actual.min(),oof.predicted.min());hi=max(oof.actual.max(),oof.predicted.max())
    ax.plot([lo,hi],[lo,hi],'k--',linewidth=1)
    ax.set(xlabel='Observed translucency score',ylabel='OOF predicted translucency score',
           title=f"Participant-level 5-fold OOF: R2={overall['R2_sklearn']:.3f}, MAE={overall['MAE']:.3f}, RMSE={overall['RMSE']:.3f}")
    fig.tight_layout();fig.savefig(OUT/'OOF_scatter.png',dpi=250);plt.close(fig)
    print('\nPOOLED SUBJECT-LEVEL OOF:',overall)
    print('Saved to:',OUT)

def main():
    global OUT
    OUT = ROOT / 'results_5fold'
    OUT.mkdir(exist_ok=True)
    random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
    scores = scores_from_csv()
    frame = prepare_images(scores)  # Decode ZIPs only once.
    for n_train in (64, 50):  # Run 64 first, then 50 automatically.
        print(f'\nSTARTING 5-FOLD SCENARIO: train={n_train}, val={80-n_train}, test=20', flush=True)
        run_scenario(frame, n_train)
    print('BOTH SCENARIOS COMPLETE', flush=True)

if __name__=='__main__':
    main()
