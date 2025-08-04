import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

VER=1
#model_name = "jhu-clsp/ettin-encoder-1b"
model_name = "/kaggle/input/ettin-encoder-1b-cv943"
EPOCHS = 3

DIR = f"ver_{VER}"
os.makedirs(DIR, exist_ok=True)
import pandas as pd, numpy as np
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
train = pd.read_csv('/kaggle/input/map-charting-student-math-misunderstandings/train.csv')
train.Misconception = train.Misconception.fillna('NA')
train['target'] = train.Category+":"+train.Misconception
train['label'] = le.fit_transform(train['target'])
n_classes = len(le.classes_)
print(f"Train shape: {train.shape} with {n_classes} target classes")
train.head()

idx = train.apply(lambda row: row.Category.split('_')[0],axis=1)=='True'
correct = train.loc[idx].copy()
correct['c'] = correct.groupby(['QuestionId','MC_Answer']).MC_Answer.transform('count')
correct = correct.sort_values('c',ascending=False)
correct = correct.drop_duplicates(['QuestionId'])
correct = correct[['QuestionId','MC_Answer']]
correct['is_correct'] = 1

train = train.merge(correct, on=['QuestionId','MC_Answer'], how='left')
train.is_correct = train.is_correct.fillna(0)
from IPython.display import display, Math, Latex

# GET ANSWER CHOICES
tmp = train.loc[idx].copy()
tmp['c'] = tmp.groupby(['QuestionId','MC_Answer']).MC_Answer.transform('count')
tmp = tmp.sort_values('c',ascending=False)
tmp = tmp.drop_duplicates(['QuestionId'])
tmp = tmp[['QuestionId','MC_Answer']]
tmp['is_correct'] = 1

# DISPLAY QUESTION AND ANSWER CHOICES
Q = tmp.QuestionId.unique()
for q in Q:
    question = train.loc[train.QuestionId==q].iloc[0].QuestionText
    choices = tmp.loc[tmp.QuestionId==q].MC_Answer.values
    labels="ABCD"
    choice_str = " ".join([f"({labels[i]}) {choice}" for i, choice in enumerate(choices)])
    
    print()
    display(Latex(f"QuestionId {q}: {question}") )
    display(Latex(f"MC Answers: {choice_str}"))
import torch
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
from datasets import Dataset
import numpy as np

tokenizer = AutoTokenizer.from_pretrained(model_name)
MAX_LEN = 256 # 256
def format_input(row):
    x = "Yes"
    if not row['is_correct']:
        x = "No"
    return (
        f"Question: {row['QuestionText']}\n"
        f"Answer: {row['MC_Answer']}\n"
        f"Correct? {x}\n"
        f"Student Explanation: {row['StudentExplanation']}"
    )

train['text'] = train.apply(format_input,axis=1)
print("Example prompt for our LLM:")
print()
print( train.text.values[0] )

lengths = [len(tokenizer.encode(t, truncation=False)) for t in train["text"]]
import matplotlib.pyplot as plt

plt.hist(lengths, bins=50)
plt.title("Token Length Distribution")
plt.xlabel("Number of tokens")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()
L = (np.array(lengths)>MAX_LEN).sum()
print(f"There are {L} train sample(s) with more than {MAX_LEN} tokens")
np.sort( lengths )

# Split into train and validation sets
train_df, val_df = train_test_split(train, test_size=0.2, random_state=42)

# Convert to Hugging Face Dataset
COLS = ['text','label']
train_ds = Dataset.from_pandas(train_df[COLS])
val_ds = Dataset.from_pandas(val_df[COLS])
# Tokenization function
def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=256)

train_ds = train_ds.map(tokenize, batched=True)
val_ds = val_ds.map(tokenize, batched=True)

# Set format for PyTorch
columns = ['input_ids', 'attention_mask', 'label']
train_ds.set_format(type='torch', columns=columns)
val_ds.set_format(type='torch', columns=columns)

from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=n_classes,
    reference_compile=False,
)

training_args = TrainingArguments(
    output_dir = f"./{DIR}",
    do_train=True,
    do_eval=True,
    eval_strategy="steps",
    save_strategy="steps", #no for no saving 
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=16*2,
    per_device_eval_batch_size=32*2,
    learning_rate=5e-5,
    logging_dir="./logs",
    logging_steps=50,
    save_steps=200,
    eval_steps=200,
    save_total_limit=1,
    metric_for_best_model="map@3",
    greater_is_better=True,
    load_best_model_at_end=True,
    report_to="none",
    bf16=False, # TRAIN WITH BF16 IF LOCAL GPU IS NEWER GPU          
    fp16=True, # INFER WITH FP16 BECAUSE KAGGLE IS T4 GPU
)
# CUSTOM MAP@3 METRIC

from sklearn.metrics import average_precision_score

def compute_map3(eval_pred):
    logits, labels = eval_pred
    probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()
    
    top3 = np.argsort(-probs, axis=1)[:, :3]  # Top 3 predictions
    match = (top3 == labels[:, None])

    # Compute MAP@3 manually
    map3 = 0
    for i in range(len(labels)):
        if match[i, 0]:
            map3 += 1.0
        elif match[i, 1]:
            map3 += 1.0 / 2
        elif match[i, 2]:
            map3 += 1.0 / 3
    return {"map@3": map3 / len(labels)}
# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    compute_metrics=compute_map3,
)

#trainer.train()

#trainer.save_model(f"ver_{VER}")      
#tokenizer.save_pretrained(f"ver_{VER}")

# Compute and print MAP@3 on validation set
val_predictions = trainer.predict(val_ds)
val_logits = val_predictions.predictions
val_labels = val_predictions.label_ids
val_map3 = compute_map3((val_logits, val_labels))
print(f"Validation MAP@3: {val_map3['map@3']:.4f}")

# Error analysis: collect top-3 predictions and compare to true label
val_probs = torch.nn.functional.softmax(torch.tensor(val_logits), dim=1).numpy()
val_top3 = np.argsort(-val_probs, axis=1)[:, :3]
val_top3_probs = np.sort(val_probs, axis=1)[:, -3:][:, ::-1]
flat_val_top3 = val_top3.flatten()
val_decoded_labels = le.inverse_transform(flat_val_top3)
val_top3_labels = val_decoded_labels.reshape(val_top3.shape)
true_labels_str = le.inverse_transform(val_labels)

error_df = val_df.reset_index(drop=True).copy()
error_df['true_label'] = true_labels_str
error_df['pred1'] = val_top3_labels[:, 0]
error_df['pred2'] = val_top3_labels[:, 1]
error_df['pred3'] = val_top3_labels[:, 2]
error_df['pred1_prob'] = val_top3_probs[:, 0]
error_df['pred2_prob'] = val_top3_probs[:, 1]
error_df['pred3_prob'] = val_top3_probs[:, 2]
error_df['correct_rank'] = [
    (row['true_label'] == row['pred1']) * 1 +
    (row['true_label'] == row['pred2']) * 2 +
    (row['true_label'] == row['pred3']) * 3
    for _, row in error_df.iterrows()
]
# 0 if not in top-3, 1 if top-1, 2 if top-2, 3 if top-3

# Filter errors (not in top-3)
errors = error_df[error_df['correct_rank'] == 0]
print(errors[['QuestionId', 'MC_Answer', 'StudentExplanation', 'true_label', 'pred1', 'pred2', 'pred3', 'pred1_prob']].head(20))

# Save errors to CSV for manual review
errors.to_csv('validation_errors.csv', index=False)

# Build frequency table for (QuestionId, MC_Answer) → most common Category:Misconception
freq_table = (
    train.groupby(['QuestionId', 'MC_Answer'])['target']
    .agg(lambda x: x.value_counts().index[0])
    .to_dict()
)

# Apply frequency-based blending to validation set
val_probs = torch.nn.functional.softmax(torch.tensor(val_logits), dim=1).numpy()
val_top3 = np.argsort(-val_probs, axis=1)[:, :3]
val_top3_probs = np.sort(val_probs, axis=1)[:, -3:][:, ::-1]
flat_val_top3 = val_top3.flatten()
val_decoded_labels = le.inverse_transform(flat_val_top3)
val_top3_labels = val_decoded_labels.reshape(val_top3.shape)

val_blended_preds = []
for i, row in val_df.reset_index(drop=True).iterrows():
    if val_top3_probs[i, 0] < 0.5:
        freq_pred = freq_table.get((row['QuestionId'], row['MC_Answer']), val_top3_labels[i, 0])
        preds = [freq_pred] + [lbl for lbl in val_top3_labels[i] if lbl != freq_pred]
        val_blended_preds.append(preds[:3])
    else:
        val_blended_preds.append(list(val_top3_labels[i]))

# Convert blended predictions to label indices for MAP@3 calculation
blended_indices = np.array([le.transform(row) for row in val_blended_preds])
true_indices = val_labels

# Compute blended MAP@3
blended_match = (blended_indices == true_indices[:, None])
blended_map3 = 0
for i in range(len(true_indices)):
    if blended_match[i, 0]:
        blended_map3 += 1.0
    elif blended_match[i, 1]:
        blended_map3 += 1.0 / 2
    elif blended_match[i, 2]:
        blended_map3 += 1.0 / 3
blended_map3 /= len(true_indices)
print(f"Validation MAP@3 with blending: {blended_map3:.4f}")

# Threshold tuning for blending on validation set
# thresholds = np.arange(0.1, 0.61, 0.1)
# best_map3 = 0
# best_threshold = 0.5
# print("\nThreshold tuning for blending on validation set:")
# for thresh in thresholds:
#     val_blended_preds = []
#     for i, row in val_df.reset_index(drop=True).iterrows():
#         if val_top3_probs[i, 0] < thresh:
#             freq_pred = freq_table.get((row['QuestionId'], row['MC_Answer']), val_top3_labels[i, 0])
#             preds = [freq_pred] + [lbl for lbl in val_top3_labels[i] if lbl != freq_pred]
#             val_blended_preds.append(preds[:3])
#         else:
#             val_blended_preds.append(list(val_top3_labels[i]))
#     blended_indices = np.array([le.transform(row) for row in val_blended_preds])
#     blended_match = (blended_indices == true_indices[:, None])
#     blended_map3 = 0
#     for i in range(len(true_indices)):
#         if blended_match[i, 0]:
#             blended_map3 += 1.0
#         elif blended_match[i, 1]:
#             blended_map3 += 1.0 / 2
#         elif blended_match[i, 2]:
#             blended_map3 += 1.0 / 3
#     blended_map3 /= len(true_indices)
#     print(f"Threshold {thresh:.2f}: Validation MAP@3 with blending: {blended_map3:.4f}")
#     if blended_map3 > best_map3:
#         best_map3 = blended_map3
#         best_threshold = thresh
# print(f"\nBest threshold: {best_threshold:.2f} with MAP@3: {best_map3:.4f}\n")

test = pd.read_csv('/kaggle/input/map-charting-student-math-misunderstandings/test.csv')
print( test.shape )
test.head()

test = test.merge(correct, on=['QuestionId','MC_Answer'], how='left')
test.is_correct = test.is_correct.fillna(0)

test['text'] = test.apply(format_input,axis=1)

test.head()

ds_test = Dataset.from_pandas(test[['text']])
ds_test = ds_test.map(tokenize, batched=True)

predictions = trainer.predict(ds_test)
probs = torch.nn.functional.softmax(torch.tensor(predictions.predictions), dim=1).numpy()

# Get top 3 predicted class indices
top3 = np.argsort(-probs, axis=1)[:, :3]   # shape: [num_samples, 3]
top3_probs = np.sort(probs, axis=1)[:, -3:][:, ::-1]  # top-3 probs, descending

# Decode numeric class indices to original string labels
flat_top3 = top3.flatten()
decoded_labels = le.inverse_transform(flat_top3)
top3_labels = decoded_labels.reshape(top3.shape)

# Blending: If model's top-1 probability is low, use frequency-based prediction as top-1
THRESHOLD = 0.10  # Tuned for best validation MAP@3

blended_preds = []
for i, row in test.iterrows():
    if top3_probs[i, 0] < THRESHOLD:
        # Use frequency-based prediction as top-1, then model's top-2 and top-3
        freq_pred = freq_table.get((row['QuestionId'], row['MC_Answer']), top3_labels[i, 0])
        # Ensure no duplicates in top-3
        preds = [freq_pred] + [lbl for lbl in top3_labels[i] if lbl != freq_pred]
        blended_preds.append(" ".join(preds[:3]))
    else:
        blended_preds.append(" ".join(top3_labels[i]))

# Save submission
sub = pd.DataFrame({
    "row_id": test.row_id.values,
    "Category:Misconception": blended_preds
})
sub.to_csv("submission.csv", index=False)
sub.head()