_base_ = [
	"./segformer_mit-b5_8xb1-160k_cityscapes-1024x1024.py",
]

# Changed from Cityscapes: BDD100K uses its own image and mask roots, but the
# model, crop size, and 19-class head stay the same in this project setup.
data_root = "data/bdd100k/"

train_dataloader = dict(
	dataset=dict(
		data_root=data_root,
		data_prefix=dict(
			img_path="bdd100k_images_10k/10k/train",
			seg_map_path="bdd100k_seg_maps/labels/train",
		),
	),
)

val_dataloader = dict(
	dataset=dict(
		data_root=data_root,
		data_prefix=dict(
			img_path="bdd100k_images_10k/10k/val",
			seg_map_path="bdd100k_seg_maps/labels/val",
		),
	),
)

test_dataloader = dict(
	dataset=dict(
		data_root=data_root,
		data_prefix=dict(
			img_path="bdd100k_images_10k/10k/val",
			seg_map_path="bdd100k_seg_maps/labels/val",
		),
	),
)

exp_name = "segformer_bdd100k_sq1"