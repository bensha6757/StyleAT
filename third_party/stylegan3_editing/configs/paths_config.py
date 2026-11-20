import os
from pathlib import Path

# Pretrained weights live in <repo>/pretrained_models unless BOUNDSTYLE_PRETRAINED is set.
_PRETRAINED = Path(os.environ.get('BOUNDSTYLE_PRETRAINED', Path(__file__).resolve().parents[3] / 'pretrained_models'))

dataset_paths = {
	'celeba_train': Path(''),
	'celeba_test': Path(''),

	'ffhq': Path(''),
	'ffhq_unaligned': Path('')
}

model_paths = {
	# models for backbones and losses
	'ir_se50': _PRETRAINED / 'model_ir_se50.pth',
	# stylegan3 generators
	'stylegan3_ffhq': _PRETRAINED / 'stylegan3-r-ffhq-1024x1024.pkl',
	'stylegan3_ffhq_pt': _PRETRAINED / 'sg3-r-ffhq-1024.pt',
	'stylegan3_ffhq_unaligned': _PRETRAINED / 'stylegan3-r-ffhqu-1024x1024.pkl',
	'stylegan3_ffhq_unaligned_pt': _PRETRAINED / 'sg3-r-ffhqu-1024.pt',
	# model for face alignment
	'shape_predictor': _PRETRAINED / 'shape_predictor_68_face_landmarks.dat',
	# models for ID similarity computation
	'curricular_face': _PRETRAINED / 'CurricularFace_Backbone.pth',
	'mtcnn_pnet': _PRETRAINED / 'mtcnn/pnet.npy',
	'mtcnn_rnet': _PRETRAINED / 'mtcnn/rnet.npy',
	'mtcnn_onet': _PRETRAINED / 'mtcnn/onet.npy',
	# classifiers used for interfacegan training
	'age_estimator': _PRETRAINED / 'dex_age_classifier.pth',
	'pose_estimator': _PRETRAINED / 'hopenet_robust_alpha1.pkl'
}

styleclip_directions = {
	"ffhq": {
		'delta_i_c': Path('editing/styleclip_global_directions/sg3-r-ffhq-1024/delta_i_c.npy'),
		's_statistics': Path('editing/styleclip_global_directions/sg3-r-ffhq-1024/s_stats'),
	},
	'templates': Path('editing/styleclip_global_directions/templates.txt')
}

interfacegan_aligned_edit_paths = {
	'age': Path('editing/interfacegan/boundaries/ffhq/age_boundary.npy'),
	'smile': Path('editing/interfacegan/boundaries/ffhq/Smiling_boundary.npy'),
	'pose': Path('editing/interfacegan/boundaries/ffhq/pose_boundary.npy'),
	'Male': Path('editing/interfacegan/boundaries/ffhq/Male_boundary.npy'),
}

interfacegan_unaligned_edit_paths = {
	'age': Path('editing/interfacegan/boundaries/ffhqu/age_boundary.npy'),
	'smile': Path('editing/interfacegan/boundaries/ffhqu/Smiling_boundary.npy'),
	'pose': Path('editing/interfacegan/boundaries/ffhqu/pose_boundary.npy'),
	'Male': Path('editing/interfacegan/boundaries/ffhqu/Male_boundary.npy'),
}
