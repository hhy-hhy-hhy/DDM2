def define_G(opt):
    model_opt = opt['model']

    # 去掉条件判断，直接执行 'mri' 分支
    from .mri_modules import unet
    from .mri_modules import diffusion as diffusion

    denoisor = unet.UNet(
        in_channel=model_opt['unet']['in_channel'],
        out_channel=model_opt['unet']['out_channel'],
        norm_groups=model_opt['unet']['norm_groups'],
        inner_channel=model_opt['unet']['inner_channel'],
        channel_mults=model_opt['unet']['channel_multiplier'],
        attn_res=model_opt['unet']['attn_res'],
        res_blocks=model_opt['unet']['res_blocks'],
        dropout=model_opt['drop_rate'],
        image_size=model_opt['diffusion']['image_size'],
        version=model_opt['unet']['version']
    )

    denoise_fn_opt = opt['noise_model']['unet']

    denoise_fn = unet.UNet(
        in_channel=denoise_fn_opt['in_channel'],
        out_channel=denoise_fn_opt['out_channel'],
        norm_groups=denoise_fn_opt['norm_groups'],
        inner_channel=denoise_fn_opt['inner_channel'],
        channel_mults=denoise_fn_opt['channel_multiplier'],
        attn_res=denoise_fn_opt['attn_res'],
        res_blocks=denoise_fn_opt['res_blocks'],
        dropout=0.,
        image_size=model_opt['diffusion']['image_size'],
        version=denoise_fn_opt['version'],
        with_noise_level_emb=False,   
    )

    netG = diffusion.GaussianDiffusion(
        denoisor,
        image_size=model_opt['diffusion']['image_size'],
        channels=model_opt['diffusion']['channels'],
        loss_type=model_opt['loss_type'],
        drop_rate=model_opt['drop_rate'],
        conditional=model_opt['diffusion']['conditional'],
        schedule_opt=model_opt['beta_schedule']['train'],
        denoise_fn=denoise_fn
    )
    
    if opt['phase'] == 'train':
        init_weights(netG, init_type='orthogonal')
    if opt['gpu_ids'] and opt['distributed']:
        assert torch.cuda.is_available()
        netG = nn.DataParallel(netG)
    return netG