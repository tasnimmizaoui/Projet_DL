from modules.data_loader import extract_cycles


train_df, val_df, test_df = extract_cycles("./data/ICBHI_final_database")

print("Train:", len(train_df))
print("Val:", len(val_df))
print("Test:", len(test_df))

print(train_df.head())
print(train_df["label"].value_counts())