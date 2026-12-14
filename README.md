<div align="center">

# CAMEL Benchmarks & Applications Experimental Code

[![arXiv][arxiv-image]][arxiv-url]
[![Documentation][docs-image]][docs-url]
[![Discord][discord-image]][discord-url]
[![X][x-image]][x-url]
[![Reddit][reddit-image]][reddit-url]
[![Wechat][wechat-image]][wechat-url]
[![Hugging Face][huggingface-image]][huggingface-url]
[![Star][star-image]][star-url]
[![Package License][package-license-image]][package-license-url]
[![PyPI Download][package-download-image]][package-download-url]
[![][join-us-image]][join-us]

</div>

<p align="center">
  <img src="./misc/Intro_high.png" alt="CAMEL Introduction" width="820">
</p>

This repository collects the experiment code for every benchmark and application reported in the [CAMEL framework paper](https://arxiv.org/abs/2612.18082), each with a step-by-step guideline so you can reproduce the results end-to-end.

<div align="center">
  <img src="./misc/stars.gif" alt="Star">
</div>

## Repository Structure & Acknowledgments

Thanks to every team behind these benchmarks and applications for their contributions! Each folder contains the implementation and a step-by-step guide so you can reproduce the results end-to-end. The person listed as *Code Owner* is the point of contact for that use case. Feel free to `@`-mention them when you [open an issue](https://github.com/camel-ai/benchmarks_and_applications/issues) about questions, bugs, or feature requests.

### `benchmarks/`

| Use Case | Code | Code Owner |
| --- | --- | --- |
| DeepResearch Bench | [deepresearch_bench/](./benchmarks/deepresearch_bench) | [@zoe-yyx](https://github.com/zoe-yyx) (Yingxuan Yang) |
| GAIA Benchmark | [gaia_benchmark/](./benchmarks/gaia_benchmark) | [@Lemaqwq](https://github.com/Lemaqwq) (Simon Chen) |
| M3Bench | [m3bench/](./benchmarks/m3bench) | [@EtaYang10th](https://github.com/EtaYang10th) (Yang Zhou) |
| MME Bench | [mme_bench/](./benchmarks/mme_bench) | [@jsqh](https://github.com/jsqh) |
| PopQA Benchmark | [popqa_benchmark/](./benchmarks/popqa_benchmark) | [@Beauty-Riceball](https://github.com/Beauty-Riceball) |
| RoboTwin 2.0 Benchmark | [robotwin_2_0_benchmark/](./benchmarks/robotwin_2_0_benchmark) | [@CSCSX](https://github.com/CSCSX) (Sixiang Chen) |
| τ²-Bench | [tau2_bench/](./benchmarks/tau2_bench) | [@Zhangzeyu97](https://github.com/Zhangzeyu97) (Zeyu Zhang) |
| Terminal-Bench | [terminal_bench/](./benchmarks/terminal_bench) | [@Michaelsqj](https://github.com/Michaelsqj) (Qijia Shen) |
| VIS_APP Benchmark | [vista_app_benchmark/](./benchmarks/vista_app_benchmark) | [@yh-yao](https://github.com/yh-yao) (Yuhang Yao) |
| Web Search Benchmarks | [web_search_benchmarks/](./benchmarks/web_search_benchmarks) | [@Lawhy](https://github.com/Lawhy) (Yuan He) |

### `applications/`

| Use Case | Code | Code Owner |
| --- | --- | --- |
| Agent as a Judge | [agent_as_a_judge/](./applications/agent_as_a_judge) | [@MAXNORM8650](https://github.com/MAXNORM8650) (Komal Kumar) |
| AIME Data Synthesis | [aime_data_synthesis/](./applications/aime_data_synthesis) | [@jjyaoao](https://github.com/jjyaoao) |
| Autonomous Data Curation | [autonomous_data_curation/](./applications/autonomous_data_curation) | [@haolpku](https://github.com/haolpku) (Hao Liang) |
| Catalysis Digital Twin | [catalysis_digital_twin/](./applications/catalysis_digital_twin) | [@sherrylixuecheng](https://github.com/sherrylixuecheng) |
| Collaborative Software Development | [collaborative_software_development/](./applications/collaborative_software_development) | [@huatl98](https://github.com/huatl98) |
| Customizable Role Playing | [customizable_role_playing/](./applications/customizable_role_playing) | [@Tsumugii24](https://github.com/Tsumugii24) (Shufan Jiang) |
| Distilling Tool Knowledge | [distilling_tool_knowledge/](./applications/distilling_tool_knowledge) | [@HxyScotthuang](https://github.com/HxyScotthuang) (Xingyue Huang) |
| Genetic Perturbation Analysis | [genetic_perturbation_analysis/](./applications/genetic_perturbation_analysis) | [@pklchristine](https://github.com/pklchristine) (Christine Kanglu Pei) |
| Interactive Medical Consultation | [interactive_medical_consultation/](./applications/interactive_medical_consultation) | [@NanshineLoong](https://github.com/NanshineLoong) |
| Long-Form Video Generation | [long_form_video_generation/](./applications/long_form_video_generation) | [@cardenasmackessy175-ship-it](https://github.com/cardenasmackessy175-ship-it) |
| One Night Ultimate Werewolf | [one_night_ultimate_werewolf/](./applications/one_night_ultimate_werewolf) | [@ziyan-wang98](https://github.com/ziyan-wang98) (Ziyan Wang) |
| Paper2Poster | [paper2poster/](./applications/paper2poster) | [@weipang142857](https://github.com/weipang142857) (Wei Pang) |
| Paper2Video | [paper2video/](./applications/paper2video) | [@Zeyu-Zhu](https://github.com/Zeyu-Zhu) |
| Scholarly Video Abstract Generation | [scholarly_video_abstract_generation/](./applications/scholarly_video_abstract_generation) | [@cardenasmackessy175-ship-it](https://github.com/cardenasmackessy175-ship-it) |
| Security Threat Simulation | [security_threat_simulation/](./applications/security_threat_simulation) | [@fish98](https://github.com/fish98) |
| Security Vulnerability Assessment | [security_vulnerability_assessment/](./applications/security_vulnerability_assessment) | [@EonHao](https://github.com/EonHao) |
| Simulating Population Decision Dynamics | [simulating_population_decision_dynamics/](./applications/simulating_population_decision_dynamics) | [@zhiyu-zhao-ucas](https://github.com/zhiyu-zhao-ucas) (Zhiyu Zhao) |
| State-based Multi-agent Harness | [state_based_multi_agent_harness/](./applications/state_based_multi_agent_harness) | [@M-X-05](https://github.com/M-X-05) (Tengxuan Liu) |

For general questions about the repository, `@`-mention [@echo-yiyiyi](https://github.com/echo-yiyiyi) (Ziyi Yang).

## Contributing More Experiments

If you'd like to contribute more experiments, we appreciate your interest in contributing to our open-source initiative. Please take a moment to review our contributing guidelines ([English](./CONTRIBUTING.md) / [中文](./CONTRIBUTING_ZH.md)) to get started on a smooth collaboration journey.🚀

We also welcome you to help CAMEL grow by sharing it on social media, at events, or during conferences. Your support makes a big difference!

## License

This repository is released under the [Apache-2.0 license](./LICENSE).

## Citation

```
@misc{org2026camelframeworkcomprehensiveframework,
      title={{CAMEL} Framework: A Comprehensive Framework for Scaling Agent Systems and Applications}, 
      author={{CAMEL-AI.org} and Guohao Li and Wendong Fan and Ziyi Yang and Aznaur Aliev and Ahmed Awelkair and Canyu Chen and Hongyi Chen and Junting Chen and Linyao Chen and Zikang Chen and Ziqi Chen and Lixue Cheng and Zifeng Ding and Yiqun Duan and Peilin Feng and Hejia Geng and Hasan Abed Al Kader Hammoud and Rui Han and Hesam Sheikh Hassani and Yuan He and Bonian Hu and Xianglong Hu and Shengsong Huang and Hani Itani and Xiaotian Jin and Neil Johnson and Shiyang Lai and Wenxuan Li and Yue Li and Yihan Lin and Yuzhe Lin and Lihua Liu and Yuzhen Mao and Rishabh and Jino Rohit and Yachao Shang and Parth Sharma and Qijia Shen and Xiangyu Shi and Yunmeng Shu and Ishneet Sukhvinder Singh and Zhilong Song and Tao Sun and Tanuj Taneja and Maoquan Wang and Yifeng Wang and Keli Wen and Bowei Xia and Chengxing Xie and Yao Xie and Yuqin Xie and Yujie Xiong and Huihui Xu and Tianqi Xu and Anjie Yang and Qianshuo Ye and Ziyu Ye and Lei Zhang and Puzhen Zhang and Qizheng Zhang and Tong Zhang and Wenjun Zhang and Yuwen Ebony Zhang and Zaibin Zhang and Zecheng Zhang and Zeyu Zhang and Yue Zhao and Yunfei Zhao and Waleed Alzarooni and Chios Chen and Liheng Chen and Sixiang Chen and Sizhou Chen and Lawrence Leroy Tze Yao Chieng and Wuzhenhan Dai and Tianyu Fu and Xin Guo and Zhaoyang Han and Jonathan Hedley and Enhao Huang and Siqi Huang and Xingyue Huang and Zhiqi Huang and Xiangru Jian and Shufan Jiang and Can Jin and Xuanfa Jin and Komal Kumar and Yueming Lai and Yutao Lai and Huatao Li and Hao Liang and Kevin Qinghong Lin and Tengxuan Liu and Zhuohan Long and Samuele Marro and Wei Pang and Kanglu Pei and Siyuan Qian and Rushi Qiang and Sisi Qu and Qiushi Sun and Ziyan Wang and Zhenhao Wong and Minghao Wu and Mingyan Wu and Qingpo Wuwu and Zhiheng Xi and Xiaofei Xie and Guochen Yan and Yingxuan Yang and Yuhang Yao and Rui Ye and Zhenfei Yin and Jialin Yu and Jiongchi Yu and Sukwon Yun and Boer Zhang and Guibin Zhang and Hejia Zhang and Junming Zhang and Kevin Zhang and Liwen Zhang and Xinnan Zhang and Zhiyu Zhao and Dongzhuoran Zhou and Heng Zhou and Yang Zhou and Yuqicheng Zhu and Zeyu Zhu and Boualem Benatallah and Abdelhamid Bouchachia and Josep Carmona and Siheng Chen and Tianlong Chen and Hisham Cholakkal and Yali Du and James Evans and Yi R. Fung and Tao Gui and Xi He and Ivan Laptev and Yiming Li and Francesco Pinto and Fabio Pizzati and Chen Qian and Kui Ren and Qibing Ren and Christian Schroeder and Mike Zheng Shou and Dacheng Tao and Athanasios V. Vasilakos and Benyou Wang and Yu Wang and Zhongyu Wei and Mengyue Yang and Zhaohui Yang and Chao Zhang and Shanghang Zhang and Weinan Zhang and Wentao Zhang and Liang Zheng and M. Tamer {\"O}zsu and Bernard Ghanem and Philip Torr},
      year={2026},
      eprint={2612.18082},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.18082}, 
}
```

## Community & Contact

For more information please contact camel-ai@eigent.ai

- **GitHub Issues:** Report bugs, request features, and track development. [Submit an issue](https://github.com/camel-ai/camel/issues)

- **Discord:** Get real-time support, chat with the community, and stay updated. [Join us](https://discord.camel-ai.org/)

- **X (Twitter):** Follow for updates, AI insights, and key announcements. [Follow us](https://x.com/CamelAIOrg)

- **Ambassador Project:** Advocate for CAMEL-AI, host events, and contribute content. [Learn more](https://www.camel-ai.org/community)

- **WeChat Community:** Scan the QR code below to join our WeChat community.

  <div align="center">
    <img src="misc/wechat.jpeg" alt="WeChat QR Code" width="200">
  </div>


<br>

[arxiv-image]: https://img.shields.io/badge/arXiv-2612.18082-b31b1b?logo=arxiv&logoColor=white
[arxiv-url]: https://arxiv.org/abs/2612.18082
[docs-image]: https://img.shields.io/badge/Documentation-EB3ECC
[docs-url]: https://camel-ai.github.io/camel/index
[star-image]: https://img.shields.io/github/stars/camel-ai/camel?label=stars&logo=github&color=brightgreen
[star-url]: https://github.com/camel-ai/benchmakrs_and_applications/stargazers
[package-license-image]: https://img.shields.io/badge/License-Apache_2.0-blue.svg
[package-license-url]: https://github.com/camel-ai/camel/blob/master/licenses/LICENSE
[package-download-image]: https://img.shields.io/pypi/dm/camel-ai

[colab-url]: https://colab.research.google.com/drive/1AzP33O8rnMW__7ocWJhVBXjKziJXPtim?usp=sharing
[colab-image]: https://colab.research.google.com/assets/colab-badge.svg
[huggingface-url]: https://huggingface.co/camel-ai
[huggingface-image]: https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-CAMEL--AI-ffc107?color=ffc107&logoColor=white
[discord-url]: https://discord.camel-ai.org/
[discord-image]: https://img.shields.io/discord/1082486657678311454?logo=discord&labelColor=%20%235462eb&logoColor=%20%23f5f5f5&color=%20%235462eb
[wechat-url]: https://ghli.org/camel/wechat.png
[wechat-image]: https://img.shields.io/badge/WeChat-CamelAIOrg-brightgreen?logo=wechat&logoColor=white
[x-url]: https://x.com/CamelAIOrg
[x-image]: https://img.shields.io/twitter/follow/CamelAIOrg?style=social
[twitter-image]: https://img.shields.io/twitter/follow/CamelAIOrg?style=social&color=brightgreen&logo=twitter
[reddit-url]: https://www.reddit.com/r/CamelAI/
[reddit-image]: https://img.shields.io/reddit/subreddit-subscribers/CamelAI?style=plastic&logo=reddit&label=r%2FCAMEL&labelColor=white
[ambassador-url]: https://www.camel-ai.org/community
[package-download-url]: https://pypi.org/project/camel-ai
[join-us]: https://eigent-ai.notion.site/eigent-ai-careers
[join-us-image]: https://img.shields.io/badge/Join%20Us-yellow?style=plastic
[image-join-us]: https://camel-ai.github.io/camel_asset/graphics/join_us.png
