#%%
import pandas as pd
#%%
train_df = pd.read_csv("train_mbrset_nooverlap.csv")
valid_df = pd.read_csv("val_mbrset_nooverlap.csv")
test_df = pd.read_csv("test_mbrset_nooverlap.csv")
full_df = pd.read_csv("labels_mbrset.csv")

train_df = train_df[train_df["file"].astype(str).str.endswith((".1", ".3"))]
valid_df = valid_df[valid_df["file"].astype(str).str.endswith((".1", ".3"))]
test_df = test_df[test_df["file"].astype(str).str.endswith((".1", ".3"))]
full_df = full_df[full_df["file"].astype(str).str.endswith((".1", ".3"))]
#%%
train_df.to_csv("train_mbrset_nooverlap_macula_only.csv", index=False)
valid_df.to_csv("val_mbrset_nooverlap_macula_only.csv", index=False)
test_df.to_csv("test_mbrset_nooverlap_macula_only.csv", index=False)
full_df.to_csv("labels_mbrset_macula_only.csv", index=False)
