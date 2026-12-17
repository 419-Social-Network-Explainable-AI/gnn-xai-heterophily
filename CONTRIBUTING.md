# Çalışma kuralları

## İş akışı

1. **İş seç.** Project board'da `Todo` sütunundan bir issue seç. `Size: L` olan işler çekilmez, önce bölünür.
2. **Sahiplen.** Başlamadan önce issue'yu kendine assign et ve `In Progress`'e taşı. Assign edilmiş bir issue'ya başkası dokunmaz.
3. **Branch aç.**
   ```bash
   git checkout main
   git pull
   git checkout -b 12-kisa-aciklama   # issue numarası + kısa açıklama
   ```
4. **Çalış, commit et.** Commit mesajları mümkünse İngilizce, repo paper'a çıktığında evrensel dursun. 
5. **PR aç.** Açıklamaya `Closes #12` yaz, kart otomatik olarak `In Review`'a geçer. Reviewer olarak bir kişi ekle.
6. **Review.** Yazar dışında herhangi biri review edebilir. Onay gelince yazar merge eder.
7. Merge olunca issue otomatik kapanır ve kart `Done`'a geçer.

## Limitler

- Kişi başı aynı anda en fazla **2** `In Progress` iş.
- Review 48 saatten fazla beklemesin
- Bekleyen bir karar veya başka bir işe bağımlılık varsa kart `Blocked`'a taşınır ve issue'ya sebebi yazılır.

## Project alanları

| Alan | Değerler | Anlamı |
|---|---|---|
| Step | `1.1` ... `1.6`, `Step 2`, `Step 3`, `Infra` | Raporda hangi adıma ait |
| Type | `Code`, `Experiment`, `Bug`, `Research`, `Doc`, `Design` | `Bug` = B-kaydı, `Research` = E-kaydı, `Design` = gereksinim/diyagram |
| Size | `S` (yarım gün altı), `M` (1-2 gün), `L` (bölünmeli) | |
| Iteration | 2 haftalık dönemler | |

## Repo'ya girmeyenler

- Veri dosyaları (`.pt`, `.pickle`, `.zip`): nereden indirileceği README'de.
- `GraphXAI/`: ayrı bir repo, kendi klonun olarak durur.
- Deneme amaçlı eğitimlerin `runs/` altındaki dosyaları. Eğitilmiş modeller repo'da `runs/` altında saklanır, ama `runs/` yalnızca toplu koşu (1.3.5) bittiğinde commit'lenir. 1 MB'ı geçen bir koşu klasörü repo'ya değil, ortak dış depolamaya konur. Ayrıntı: [docs/run-format.md](docs/run-format.md).

`git add .` yerine dosya veya klasör adı yaz, yanlışlıkla bunlardan biri girmesin veya `.gitignore`a ekle. Commit'ten önce `git status`.

## Kırılmalar ve araştırma kayıtları

- Kütüphane, ortam veya veride bir sorun bulursan **Kırılma (B)** template'iyle issue aç. Çözülünce `docs/BREAKS.md`'ye Kök neden / Kanıt / Karar formatında işlenir.
- Açık araştırma soruları (E-kayıtları) `Type: Research` olarak takip edilir.
