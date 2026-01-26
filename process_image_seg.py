import pandas as pd
import subprocess
import tensorflow as tf
import dask.dataframe as dd
from waymo_open_dataset import dataset_pb2 as open_dataset
from waymo_open_dataset import v2
from PIL import Image
import cv2
from waymo_open_dataset.utils import camera_segmentation_utils
import warnings
import numpy as np
import os
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

def read(context_name: str, tag: str, dataset_dir: str = './tmp/') -> dd.DataFrame:
    paths = tf.io.gfile.glob(f'{dataset_dir}/{tag}/{context_name}.parquet')
    return dd.read_parquet(paths)
    
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Process Waymo image and segmentation data.")
    parser.add_argument('--mode', type=str, default='training', help='Dataset mode: training / validation / test')
    parser.add_argument('--output_dir', type=str, default='./waymo/', help='Output directory for processed images and segmentations')
    parser.add_argument('--workers', type=int, default=4, help='Number of parallel processes')
    parser.add_argument('--no_rgb', action='store_true', help='If set, do not process RGB images')
    parser.add_argument('--no_semseg', action='store_true', help='If set, do not process semantic segmentations')
    parser.add_argument('--no_instance', action='store_true', help='If set, do not process instance segmentations')
    
    args = parser.parse_args()
    mode = args.mode
    no_rgb = args.no_rgb
    no_semseg = args.no_semseg
    no_instance = args.no_instance
    
    assert mode in ['training', 'validation', 'test'], "Mode must be one of: training, validation, test"
    
    path = f"./2d_pvps_{mode}_frames.txt"
    output_dir = os.path.join(args.output_dir, mode)

    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'semseg'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'insseg'), exist_ok=True)

    df = pd.read_csv(path, header=None, names=['context_name', 'ts'])
    all_contexts = df['context_name'].unique().tolist()
    print(f"Total unique contexts: {len(all_contexts)}")

    
    ## This would be the for loop
    for context_name in all_contexts:
        print(f"Processing context: {context_name}")

        subprocess.run(['mkdir', '-p', './tmp/camera_segmentation'])
        subprocess.run(['mkdir', '-p', './tmp/camera_image'])

        subprocess.run(['gsutil', '-m', 'cp', f'gs://waymo_open_dataset_v_2_0_1/training/camera_segmentation/{context_name}.parquet', './tmp/camera_segmentation/'])
        subprocess.run(['gsutil', '-m', 'cp', f'gs://waymo_open_dataset_v_2_0_1/training/camera_image/{context_name}.parquet', './tmp/camera_image/'])

        merged_df = v2.merge(read(context_name=context_name, tag='camera_image'), read(context_name=context_name, tag='camera_segmentation'))

        context_df = df[df['context_name'] == context_name]
        timestamps = context_df['ts'].tolist()

        # Setup constants
        target_cam = open_dataset.CameraName.FRONT
        target_ts_set = set(timestamps) 
        merged_df = merged_df[
            (merged_df['key.camera_name'] == target_cam) & 
            (merged_df['key.frame_timestamp_micros'].isin(target_ts_set))
        ]

        print(f"Found {len(merged_df)} matched pairs out of {len(timestamps)} requested timestamps.")

        final_images = []
        final_segmentations = []
        final_timestamps = []
        final_instances = []
        for _, row in merged_df.iterrows():
            cam_image = v2.CameraImageComponent.from_dict(row)
            cam_seg = v2.CameraSegmentationLabelComponent.from_dict(row)

            img_rgb = tf.image.decode_jpeg(cam_image.image).numpy()
            
            panoptic_label = camera_segmentation_utils.decode_single_panoptic_label_from_proto(cam_seg)
            semantic_label, instance_label = camera_segmentation_utils.decode_semantic_and_instance_labels_from_panoptic_label(
                panoptic_label, cam_seg.panoptic_label_divisor
            )
            
            final_timestamps.append(row['key.frame_timestamp_micros'])
            final_images.append(img_rgb)
            final_segmentations.append(semantic_label)
            final_instances.append(instance_label)
            
        image_seg_pairs = {
            "ts": final_timestamps,
            "image": final_images,
            "segmentation": final_segmentations,
            "instance": final_instances,
        }

        ALPHA = 0.5  # Transparency of the segmentation mask (0.0 = invisible, 1.0 = solid)
        DELAY_MS = 1  # 0.5 seconds delay

        # Setup OpenCV Window
        window_name = "Waymo Overlay Visualization"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 640, 360) # Optional: Set a reasonable default size

        print("Starting visualization. Press 'q' in the window to stop early.")

        num_frames = len(image_seg_pairs["ts"])

        # Iterate using zip to get image and mask simultaneously
        for i, (img_rgb, seg_mask, instance_mask) in enumerate(zip(image_seg_pairs["image"], image_seg_pairs["segmentation"], image_seg_pairs["instance"])):
            
            img_rgb_uint8 = img_rgb.astype(np.uint8)
            if seg_mask.ndim == 3:
                seg_mask = np.squeeze(seg_mask)

            # colored_mask_rgb = camera_segmentation_utils.semantic_label_to_rgb(seg_mask)
            colored_mask_rgb = camera_segmentation_utils.panoptic_label_to_rgb(semantic_label=seg_mask, instance_label=instance_mask)
            img_pil = Image.fromarray(img_rgb_uint8)
            # seg_pil = Image.fromarray(colored_mask_rgb)
            # print(instance_mask.shape, instance_mask.dtype, np.min(instance_mask), np.max(instance_mask))
            # instance_pil = Image.fromarray(instance_mask)
            
            if not no_rgb:
                img_pil.save(os.path.join(output_dir, 'images', f'{context_name}_{image_seg_pairs["ts"][i]}.png'))
            if not no_semseg:
                # seg_pil.save(os.path.join(output_dir, 'semseg', f'{context_name}_{image_seg_pairs["ts"][i]}.png'))
                cv2.imwrite(os.path.join(output_dir, 'semseg', f'{context_name}_{image_seg_pairs["ts"][i]}.png'), seg_mask)
            if not no_instance:
                # instance_pil.save(os.path.join(output_dir, 'insseg', f'{context_name}_{image_seg_pairs["ts"][i]}.png'))
                cv2.imwrite(os.path.join(output_dir, 'insseg', f'{context_name}_{image_seg_pairs["ts"][i]}.png'), instance_mask)
            beta = 1.0 - ALPHA
            overlay_rgb = cv2.addWeighted(img_rgb_uint8, beta, colored_mask_rgb, ALPHA, 0)

            overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)

            ts_str = str(image_seg_pairs["ts"][i])
            cv2.putText(overlay_bgr, f"Frame {i+1}/{num_frames} TS:{ts_str}", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow(window_name, overlay_bgr)

            if cv2.waitKey(DELAY_MS) & 0xFF == ord('q'):
                print("Visualization stopped by user.")
                break
        # remove temporary files
        subprocess.run(['rm', '-rf', './tmp/camera_segmentation/'])
        subprocess.run(['rm', '-rf', './tmp/camera_image/'])
    # Cleanup
    cv2.destroyAllWindows()
    print("Finished.")

if __name__ == "__main__":
    main()