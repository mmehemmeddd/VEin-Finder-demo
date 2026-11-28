# Modular Vein Finder (Damar Aşkarlayıcı) Prototipi

> **15–20 sm LED işıq mənbəyi ilə işləyən, dəri və toxuma optik simulyasiyası və real vaxt damar aşkarlama sistemi (gələcək ESP32 mikrokontroller inteqrasiyası üçün modul arxitektura).**  
>  
> 👤 **Müəllif:** **by Mahammad**

---

## 🌐 Canlı İnteraktiv Veb Tətbiq (Web App / Sayt Forması)

Layihə həm masaüstü Python tətbiqi, həm də brauzerdə açılan tam interaktiv **Web App** (Sayt) kimi istifadəyə hazırdır:

- **İnteraktiv Virtual Qol Xəritəsi**: Skaneri qolun fərqli nahiyələrinə (*Dirsək bükümü, Ön qol, Bilək, Əl arxası*) apardıqca və ya toxunduqca həmin nahiyəyə məxsus unikal damar anatomiyası generasiya olunur.
- **Dəriyə Tutanda Fərqli Damar**: "🎯 Dəriyə Tut" düyməsi hər klikdə dərinin altındakı fərqli venoz şəbəkəni sıfırdan simulyasiya edir.
- **15–20 sm LED Məsafə Slayderi**: İşıq mənbəyinin məsafəyə görə zəifləməsi (tərs kvadrat qanunu) və 15 sm-dən yaxın olduqda dəridə yaranan parlaqlıq/glare əks olunması real vaxtda modelləşdirilir.
- **Real Vebkamera Dəstəyi**: Tək kliklə simulyasiyadan real kompüter/telefon kamerasına keçərək öz qolunuzu canlı test edə bilərsiniz.
- **İşə salmaq üçün**: Sadəcə [`run_web.bat`](./run_web.bat) faylına iki dəfə klikləyin və ya `python web_app.py` əmrini icra edin.

---

## 🌟 Əsas Arxitektura və Xüsusiyyətlər

### Mərhələ 1: 15–20 sm LED İşıqlandırma & Optik Simulyasiya (`simulation.py`)

- **Həqiqi Dərialtı Toxuma və Şaxələnən Venoz Şəbəkə Modeli**:
  - Epidermal və dermal səpələnmə qatı, dərinin mikro-teksturası (melanin ləkələri, məsamə küyü).
  - Təbii əyrilik və şaxələnməyə malik stoxastik venoz ağac modeli: əsas dərialtı damarlar (*cephalic, basilic, median cubital*) və onlardan ayrılan 1.5–9.0 piksel radiuslu köməkçi damarlar.
  - Dərinlikdən asılı foton səpələnməsi: səthə yaxın damarlar (0.5–1.0 mm) kəskin konturlarla, dərindəki damarlar (1.5–2.5 mm) isə toxuma səpələnməsi səbəbilə daha yayğın və yumşaq kənarlarla görünür.
- **Fiziki 15–20 sm LED İşıqlandırma Modeli (10–30 sm Slayder, 15–20 sm Fokus)**:
  - **Tərs Kvadrat Qanunu (Inverse-Square Law)**: Şüalanma intensivliyinin məsafədən asılı olaraq $(d_{\text{ref}} / R(x,y))^2$ nisbətində zəifləməsi.
  - **Kosinus Güclü Şüa Bucaq Profili**: Mərkəzdə ən parlaq, kənarlara doğru təbii vinyetka (qaranlıqlaşma) yaradan $\cos^{m+1}(\theta)$ yayılma modeli.
  - **Hemoqlobinin İşıq Udulması (NIR)**: Qandakı deoksigen və oksigen hemoqlobinin 760–850 nm yaxın infraqırmızı işığı güclü udması nəticəsində damarların ətraf toxumadan daha qaranlıq görünməsi.
  - **Səth Parıltısı və Spekulyar Glare**: LED çox yaxın olduqda ($d < 15\text{ sm}$) və ya gücü yüksək olduqda ($\text{PWM} > 200$) dərinin səthində yaranan parlaq ağ doymuş parıltı (əks olunma) effekti.
  - **Sensor Küyü**: İşıq səviyyəsinə uyğunlaşdırılmış real Puasson/Qauss sensor küyü.

---

### Mərhələ 2: NumPy + OpenCV Damar Aşkarlama Boru Kəməri (`processor.py`)

1. **Kanal Seçimi və Qreyskal Çevrilməsi**: Hemoqlobin kontrastının ən yüksək olduğu NIR/Qırmızı və Yaşıl kanalların optimal çəkili kombinasiyası.
2. **Parıltının Qarşısının Alınması (Glare Suppression)**: Səthdə yaranan doymuş ağ parıltı nöqtələrinin ($I > 248$) avtomatik yumşaldılması.
3. **Kənarları Qoruyan Səs-Küyün Təmizlənməsi**: Damar kənarlarının itiliyini qoruyaraq dəri küyünü hamarlayan Bilateral (`cv2.bilateralFilter`) və ya Qauss süzgəci.
4. **İşıqlanmanın Düzləşdirilməsi (Background Removal)**: 15–20 sm LED-in yaratdığı mərkəz parlaqlığı və kənar qaranlığını aradan qaldıran aşağı tezlikli fon çıxarılması.
5. **Yerli Kontrastın Gücləndirilməsi (CLAHE)**: Tənzimlənə bilən `clipLimit` və 8×8 bloklar üzrə yerli adaptiv histoqram bərabərləşdirməsi.
6. **Çoxmiqyaslı Morfoloji Damar Seçimi**: Nazik və qalın damarları eyni anda seçib ayıran çoxmiqyaslı Black Top-Hat süzgəci ($\text{Closing}(I) - I$).
7. **5 Fərqli Klinik Görüntü Rejimi**:
   - `Mode 0: Side-by-Side`: Solda 15–20 sm LED altındakı xam kamera görüntüsü, sağda isə emal olunmuş damar xəritəsi yan-yana.
   - `Mode 1: AR Projector Overlay`: Klinik damar proyektorları (*AccuVein*) kimi, aşkarlanmış damarların birbaşa dərinin üzərinə parlaq yaşıl lazerlə proyeksiyası.
   - `Mode 2: Clinical Inverted Grayscale`: Qara fonda ağ parıldayan yüksək kontrastlı damarlar (iynə və kateter tətbiqi üçün).
   - `Mode 3: False-Color Heatmap`: Damar dərinliyi və siqnal etibarlılığını göstərən JET istilik xəritəsi.
   - `Mode 4: 2x2 Quad View`: Eyni anda 4 mərhələnin diaqnostik baxışı (Xam, Düzləşdirilmiş Fon, CLAHE, AR Nəticə).

---

### Aparat Körpüsü və Gələcək ESP32 İnteqrasiyası (`esp32_bridge.py` və `esp32_firmware/`)

- **Vahid Kamera Mənbə Keçiricisi**:
  - `SIMULATED`: 15–20 sm prosedural optik dəri simulyasiyası.
  - `WEBCAM`: Kompüterə qoşulmuş USB və ya NIR kamera.
  - `ESP32_STREAM`: ESP32-CAM modulunun Wi-Fi üzərindən canlı HTTP/MJPEG yayımı (`http://192.168.4.1:81/stream`).
- **LED Parlaqlığına Nəzarət**: Serial port və HTTP üzərindən 8-bit LED PWM əmrləri (`0–255`).
- **Lazer Məsafə Telemetriyası**: ESP32-yə qoşulmuş VL53L0X Time-of-Flight (ToF) lazer sensorundan real məsafənin oxunması.
- **Klinik Məsafə Nəzarətçisi**: Məsafə 15–20 sm hədəfindən kənara çıxdıqda dərhal rəngli bildirişlər verir:
  - **`15.0 – 20.0 sm`**: `[OPTIMAL 15-20 sm] - READY` (Yaşıl — işə tam hazır)
  - **`< 15.0 sm`**: `[TOO CLOSE <15 sm] - GLARE RISK` (Narıncı — parıltı riski)
  - **`> 20.0 sm`**: `[TOO FAR >20 sm] - LOW SIGNAL` (Qırmızı — zəif işıq siqnalı)
- **Hazır Arduino Kodu**: ESP32 / ESP32-CAM üçün proqramlaşdırılmış hazır kod: `esp32_firmware/vein_finder_esp32.ino`.

---

## 📁 Repositoriya Strukturu

```
vein_finder/
├── index.html                 # İnteraktiv Qol Xəritəli və Canlı Vebkamera dəstəkli Web App (Sayt)
├── web_app.py                 # Brauzeri avtomatik açan yerli Veb Server skripti
├── run_web.bat                # 1 kliklə Veb Tətbiqi brauzerdə açan icra faylı
├── run.bat                    # 1 kliklə Masaüstü GUI tətbiqini açan icra faylı
├── simulation.py              # 15-20 sm LED optik modeli və şaxələnən damar toxuması simulyatoru
├── processor.py               # NumPy və OpenCV damar aşkarlama və gücləndirmə boru kəməri
├── esp32_bridge.py            # ESP32 aparat körpüsü, PWM nəzarəti və kamera axını keçiricisi
├── main.py                    # Canlı tənzimləmə slayderləri olan masaüstü tətbiqi (OpenCV / Tkinter)
├── test_pipeline.py           # Avtomatlaşdırılmış fizika və dəqiqlik testləri
├── test_outputs/              # 12 sm, 17.5 sm və 26 sm məsafələrdə generasiya olunmuş nümunə çıxışlar
│   ├── demo_0_side_by_side.bmp
│   ├── demo_1_ar_projector_overlay.bmp
│   ├── demo_2_heatmap.bmp
│   └── demo_4_quad_diagnostic.bmp
├── esp32_firmware/
│   └── vein_finder_esp32.ino  # ESP32 / ESP32-CAM üçün birbaşa mikrokontrollerə yüklənən kod
└── README.md                  # Ətraflı texniki təlimat sənədi (by Mahammad)
```

---

## 🚀 Başlanğıc və Tələblər

### 1. Tələb olunan Kitabxanalar
- Python 3.9+ (Python 3.15 daxil olmaqla tam test edilib)
- Kitabxanaları quraşdırmaq üçün:
  ```bash
  pip install opencv-python numpy
  ```
  *(ESP32 ilə fiziki serial əlaqə üçün istəyə bağlı: `pip install pyserial`)*

> **Uyğunluq Qeydi**: Sistem OpenCV (`cv2`) mövcud olduqda tam aparat sürətləndirməsindən istifadə edir, OpenCV olmadıqda isə avtomatik olaraq təmiz NumPy vektorlaşdırılmış filtrlərinə və yerli Tkinter qrafik interfeysinə keçir. Bu sayədə bütün əməliyyat sistemlərində heç bir xəta vermədən işləyir.

---

### 2. Tətbiqi Necə İşə Salmaq Olar?

#### Seçim A: İnteraktiv Veb Tətbiq (Sayt Forması)
Ən rahat üsuldur, brauzerdə açılır:
- Qovluqdakı **`run_web.bat`** faylına iki dəfə klikləyin, və ya terminalda icra edin:
  ```bash
  python web_app.py
  ```

#### Seçim B: Masaüstü İnteraktiv Tətbiq
- Qovluqdakı **`run.bat`** faylına iki dəfə klikləyin, və ya terminalda icra edin:
  ```bash
  python main.py
  ```

---

### 🎛️ İdarəetmə Slayderləri və Tənzimləmələr

| Slayder / Nəzarət | Diapazon | Standart | Təyinatı |
|---|---|---|---|
| **LED Distance (sm)** | 10.0 – 30.0 sm | **17.5 sm** | 15–20 sm klinik hədəf məsafəsi və tərs kvadrat zəifləməsi |
| **LED Brightness / PWM** | 0 – 255 | **180** | İşıqlandırma gücü və spekulyar parıltı həddi |
| **CLAHE Contrast** | 1.0 – 10.0 | **3.5** | Damar konturlarının yerli kontrast gücləndirilməsi |
| **Vessel Boost** | 1 – 15 | **6** | Çoxmiqyaslı morfoloji filtr gücü |
| **View Mode** | 0 – 4 | **0 (Side-by-Side)** | Side-by-Side, AR Proyektor, Qreyskal, İstilik Xəritəsi, Quad Baxış |

#### Qısayol Düymələri:
- `[Q]` və ya `[ESC]`: Proqramdan çıxış
- `[S]`: Cari kadrın yüksək keyfiyyətli şəklini yadda saxla
- `[R]`: Dərhal yeni fərqli damar anatomiyası generasiya et
- `[M]`: Növbəti görüntü rejiminə keç
- `[C]`: Simulyasiya ilə real vebkamera arasında keçid et

---

### 💻 Əmr Sətri (CLI) Seçimləri

```bash
# 18 sm məsafədə birbaşa AR Yaşıl Proyektor rejimində açmaq:
python main.py --distance 18.0 --pwm 190 --mode 1

# Birbaşa USB Vebkamera ilə açmaq:
python main.py --source webcam

# ESP32-CAM Wi-Fi video axını ilə açmaq:
python main.py --source esp32_stream --esp32-ip 192.168.4.1

# 50 kadrliq avtomatik sürət testini icra etmək:
python main.py --benchmark
```

---

### 🧪 Avtomatlaşdırılmış Test və Yoxlama

Fizika modelini (12 sm, 17.5 sm, 26 sm) yoxlamaq və nümunə şəkilləri çıxarmaq üçün:
```bash
python test_pipeline.py
```
Nəticə şəkilləri [`test_outputs/`](./test_outputs) qovluğuna yazılır.

---

## 🔌 ESP32 Aparat Birləşmə Sxemi

```
                      +-------------------+
                      |     ESP32 /       |
                      |    ESP32-CAM      |
                      +-------------------+
                        | GPIO 4    | 3.3V, GND, GPIO 14 (SDA), GPIO 15 (SCL)
                        v           v
               +---------------+  +------------------+
               | MOSFET Sürücü |  |  VL53L0X Time-   |
               | (IRFZ44N /    |  |  of-Flight (ToF) |
               |  AO3400)      |  |  Lazer Sensoru   |
               +---------------+  +------------------+
                        | (PWM)             | (Məsafə: 15-20 sm)
                        v                   v
               +---------------+     Xəstənin Qolu / Dəri
               | 850nm / 760nm |   ========================
               | NIR LED Massiv|
               +---------------+
```

1. **Kodu Yükləyin**: Arduino IDE-də `esp32_firmware/vein_finder_esp32.ino` faylını açıb ESP32 modulunuza yazın.
2. **Serial Əlaqə**: ESP32-ni USB ilə qoşun: `python main.py --port COM3`.
3. **Wi-Fi Video Axını**: ESP32-CAM-i yandırın, Wi-Fi şəbəkəsinə qoşulun və işə salın:  
   `python main.py --source esp32_stream --esp32-ip 192.168.4.1`.

---

> **Müəllif:** **by Mahammad**  
> **Layihə Repositoriyası:** [https://github.com/mmehemmeddd/VEin-Finder-demo](https://github.com/mmehemmeddd/VEin-Finder-demo)
