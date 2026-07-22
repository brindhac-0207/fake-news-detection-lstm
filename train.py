# import libraries
import pandas as pd
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

#load the clean dataset
news = pd.read_csv("dataset/clean_news.csv")

#separate features and labels
# Remove rows with missing values
news = news.dropna(subset=["text"])

# Convert text column to string
news["text"] = news["text"].astype(str)

X = news["text"]
y = news["label"]

#split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

#create the tokenizer
max_words = 10000

tokenizer = Tokenizer(
    num_words=10000,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X_train)

# convert text into numbers
X_train_seq = tokenizer.texts_to_sequences(X_train)

X_test_seq = tokenizer.texts_to_sequences(X_test)

#padding 
max_length = 200

X_train_pad = pad_sequences(
    X_train_seq,
    maxlen=max_length
)

X_test_pad = pad_sequences(
    X_test_seq,
    maxlen=max_length
)

#check the shape
print(X_train_pad.shape)

print(X_test_pad.shape)

#save the tokenizer
with open("models/tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)

#check everything
print("Vocabulary Size:", len(tokenizer.word_index))

print("Training Shape:", X_train_pad.shape)

print("Testing Shape:", X_test_pad.shape)

#build the model
vocab_size = 10000
embedding_dim = 128
max_length = 200

model = Sequential()

model.add(
    Embedding(
    input_dim=vocab_size,
    output_dim=embedding_dim,
    mask_zero=True
)
)

model.add(LSTM(128))

model.add(Dropout(0.5))

model.add(Dense(64, activation="relu"))

model.add(Dense(1, activation="sigmoid"))

#compile the model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

#early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

#train the model
history = model.fit(
    X_train_pad,
    y_train,
    epochs=15,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stop]
)

#evaluate the model
loss, accuracy = model.evaluate(X_test_pad, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

#save the model
model.save("models/fake_news_model.keras")

print("Model Saved Successfully!")


#accuracy plot
plt.figure(figsize=(8,5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()

plt.show()

#loss plot
plt.figure(figsize=(8,5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()

plt.show()