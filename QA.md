您好，目前理解是：需要基于 LingBot-VLA 2.0 预训练模型，训练 supervision 只能来自官方规定的 clean 数据，但允许调整模型结构、训练策略和推理策略。

想确认以下几种做法是否允许：

1. 在 LingBot-VLA 2.0 基础上进行较大结构改造，例如新增或替换 vision module、fusion/temporal module、action head 等；是否有必须保留的模块或参数比例要求？
2. 是否允许引入公开的 pretrained module / weights，例如其他公开 vision encoder、depth/segmentation encoder 等，前提是不使用任何额外机器人 demonstration 或外部数据重新训练这些模块？如果允许，是否只需在 README 中注明来源和使用方式？
3. 是否允许针对 50 个任务使用 task-specific 的 LoRA / adapter / head / checkpoint，并在推理时根据已知的 task instruction 或 task ID 进行路由？还是最终必须由一个完全统一的 checkpoint 完成全部 50 个任务？
4. 推理阶段是否允许使用多个 checkpoint/model 做 ensemble，或加入 temporal ensemble、replanning、action smoothing、confidence gating 等额外推理模块？

如果上述方式赛事规则没有特别禁止，是否都可以理解为允许使用，只需要在提交材料和 README 中完整说明并保证可复现即可？




@郑煜坤  针对你的问题，这个是我们的详细回复
1. 只要是基于LingBot-VLA 2.0 基础上（即主干模型是从LingBot-VLA 2.0 初始化而来）改进就行，没有要求必须保留模块和参数比例。
2. 其他公开 vision encoder、depth/segmentation encoder允许使用，为主办方能审核复现验证来保证公平性，需要在 README 中注明来源和使用方式。
3. 不可以，这种提前根据任务ID进行路由的方式在instruction following方面就不公平了。
4. 同上，不允许根据题目（任务ID、instruction等信息）来做确定性的路由等推理阶段的加强；即最终推理的时候只能是一份权重。




@冯宝枢 
1. 需要选手自测并提交，JSON 次数根据实测的情况填写即可。
2. LoRA和全参都可以
3. 赛题说明了提交Aloha-AgileX的结果；Curobo和MPlib都可以，允许开启expert_check，专家失败最多允许5次尝试；
4. 使用选手提交的脚本，官方评测硬件不限制，但需要选手在提交材料中讲清楚。自定义模型结构、推理策略和依赖等信息均在提交材料中说明清楚。
