# Emplacement du PipelineModel Spark

Copiez ici **le dossier sauvegardé par le notebook Colab** (`/content/electricity_model`) pour obtenir :

```
model/electricity_model/
├── metadata/
└── stages/
    ├── 0_VectorAssembler_xxxx/
    └── 1_<MeilleurModèle>_xxxx/
```

Ce dossier contient volontairement **aucun modèle de remplacement** : SmartEnergy AI refuse de produire des
prédictions sans votre PipelineModel d'origine (message d'erreur explicite dans l'application).
Voir le README principal, section « Emplacement du modèle ».
