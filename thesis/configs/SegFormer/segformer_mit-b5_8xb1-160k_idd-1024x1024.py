_base_ = [
	"./segformer_mit-b5_8xb1-160k_cityscapes-1024x1024.py",
]

# Changed from Cityscapes: IDD uses the same leftImg8bit/gtFine structure in
# this workspace, so only the dataset root and split paths need to change.
data_root = "data/idd/idd-segmentation/IDD_Segmentation/"

train_dataloader = dict(
	dataset=dict(
		data_root=data_root,
		data_prefix=dict(
			img_path="leftImg8bit/train",
			seg_map_path="gtFine/train",
		),
	),
)

val_dataloader = dict(
	dataset=dict(
		data_root=data_root,
		data_prefix=dict(
			img_path="leftImg8bit/val",
			seg_map_path="gtFine/val",
		),
	),
)

test_dataloader = dict(
	dataset=dict(
		data_root=data_root,
		data_prefix=dict(
			img_path="leftImg8bit/val",
			seg_map_path="gtFine/val",
		),
	),
)

exp_name = "segformer_idd_sq1"