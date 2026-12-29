# safeLLMEngine — Sıfır Dış Ağ (Zero-Egress) GGUF Çıkarım Servisi

`safeLLMEngine`, bulut sunucunuza (VM / Bare-Metal / Konteyner) indirdiğiniz **`.gguf`** formatındaki LLM modellerini **hiçbir verinin dışarı çıkamayacağı** çok katmanlı güvenlik mimarisiyle çalıştıran, sıfır üçüncü parti bağımlılıklı (`stdlib`-only) bir Go projesidir.

## Çok Katmanlı Gizlilik Mimarisi (Defense-in-Depth)

1. **Sıfır Üçüncü Parti Go Bağımlılığı (`go.mod`)**: Harici Go paketi kullanılmaz; gizli telemetri veya tedarik zinciri (`init()`) sızıntısı riski yoktur.
2. **Go Çalışma Zamanı Ağ & DNS Kilidi (`internal/netguard`)**:
   - `http.DefaultTransport` ve `net.DefaultResolver` süreç başlar başlamaz devre dışı bırakılır (HTTP ve DNS üzerinden veri sızdırma engellenir).
   - Proxy, bulut kimlik bilgileri ve telemetri ortam değişkenleri (`HTTPS_PROXY`, `HF_TOKEN`, `AWS_*`, `OPENAI_*`, `OTEL_*`) bellekten silinir.
3. **Bellek Dökümü Kilidi (`RLIMIT_CORE=0` & `PR_SET_DUMPABLE=0`)**:
   - Süreç çökse bile RAM'deki prompt/yanıt verileri asla diske `core dump` olarak yazılmaz; diğer süreçlerin `ptrace` ile belleği okuması engellenir.
   - İstek/yanıt tamponları (`payload` ve `stream buffer`) işlem bitiminde sıfırlanır (`0x00` ile silinir) ve **hiçbir prompt loglanmaz**.
4. **Çevrimdışı GGUF v2/v3 Doğrulayıcı (`internal/gguf`)**:
   - Dosyanın gerçek bir `.gguf` ikili başlığına sahip olduğunu, izinli klasör dışına (`symlink` kaçışı) çıkmadığını, herkese yazılabilir (`world-writable`) olmadığını ve `SHA-256` özetini doğrular.
5. **Ağsız Motor İzolasyonu (`CLONE_NEWNET` + `AF_UNIX` Soket)**:
   - `llama-server` (`LLAMA_CURL=OFF` ile derlenmiş), Linux `CLONE_NEWNET` ile **ağ kartı olmayan boş bir network namespace** içinde başlatılır ve TCP portu bile açmadan yalnızca `0600` izinli özel bir **Unix Domain Socket** üzerinden Go süreciyle konuşur.
   - Dış API de varsayılan olarak sadece sunucu içi **Unix Domain Socket** (`unix:///tmp/safellm/api.sock`) veya `127.0.0.1` üzerinde açılır (`0.0.0.0` ve yerel ağ IP'leri kod seviyesinde reddedilir).

---

## Kurulum ve Derleme

```bash
go build -trimpath -ldflags="-s -w" -o safellm ./cmd/safellm
```

## Kullanım

### 1. Sunucunun Sıfır-Dış-Ağ Durumunu Denetleme (`audit`)
Hiçbir ağ paketi göndermeden çekirdek yönlendirme tablosunu (`/proc/net/route`), ağ arayüzlerini ve `CLONE_NEWNET` izolasyon desteğini kontrol eder:

```bash
./safellm audit
```

### 2. İndirilen `.gguf` Modelini Çevrimdışı Doğrulama (`inspect`)

```bash
./safellm inspect --model /srv/llm-models/llama-3-8b-instruct.Q4_K_M.gguf
```

Belirli bir `SHA-256` özetiyle zorunlu doğrulama:

```bash
./safellm inspect \
  --allowed-dir /srv/llm-models \
  --model /srv/llm-models/llama-3-8b-instruct.Q4_K_M.gguf \
  --sha256 <64-karakter-sha256>
```

### 3. İzole Servisi Başlatma (`serve`)

TCP portu bile açmadan, yalnızca aynı sunucudaki yetkili uygulamanızın okuyabileceği Unix Domain Socket üzerinde çalıştırma:

```bash
SAFELLM_API_TOKEN="yerel-servis-gizli-anahtari" ./safellm serve \
  --allowed-dir /srv/llm-models \
  --model /srv/llm-models/llama-3-8b-instruct.Q4_K_M.gguf \
  --llama-bin /usr/local/bin/llama-server \
  --listen unix:///tmp/safellm/api.sock
```

### 4. Aynı Sunucudaki Diğer Servislerden Unix Socket ile Çağırma

**curl ile test:**
```bash
curl --unix-socket /tmp/safellm/api.sock \
  -H "Authorization: Bearer yerel-servis-gizli-anahtari" \
  -H "Content-Type: application/json" \
  http://localhost/v1/chat/completions \
  -d '{
    "messages": [
      {"role": "system", "content": "Sen kurum içi gizli belge analiz asistanısın."},
      {"role": "user", "content": "Bu sözleşmedeki risk maddelerini özetle."}
    ],
    "temperature": 0.2
  }'
```

---

## Üretim Ortamı (Cloud VM / Multi-Container / Kubernetes)

### 1. Multi-Container (Docker Compose — Önce NVIDIA CUDA, Yoksa CPU)
`safellm-gateway` ([Dockerfile.gateway](deploy/Dockerfile.gateway) — shell'siz `FROM scratch`, ~7 MB) ve `llama-engine` ([Dockerfile.engine](deploy/Dockerfile.engine) — `LLAMA_CURL=OFF`) iki ayrı konteyner olarak çalışır:
- Her iki konteyner de **`network_mode: none`** (sıfır ağ kartı) ve **`read_only: true`** ile başlatılır.
- Aralarındaki iletişim tamamen RAM üzerindeki (`tmpfs`) `0600` izinli Unix Domain Socket (`engine.sock`) üzerinden yapılır.
- Aynı iki imaj, Kubernetes'e geçildiğinde hiç kod değiştirmeden **Sidecar Pod** (`emptyDir: { medium: Memory }` + `NetworkPolicy egress: []`) olarak ölçeklenir.

Otomatik NVIDIA CUDA → CPU algılaması ile başlatma:
```bash
./deploy/up.sh
```

Başladıktan sonra test:
```bash
curl --unix-socket ./run/api/api.sock \
  -H "Authorization: Bearer $(cat ./deploy/api.token)" \
  http://localhost/v1/health
```

### 2. Tek Sunucuda Systemd (`deploy/safellm.service`)
`PrivateNetwork=yes` ve `RestrictAddressFamilies=AF_UNIX` sayesinde işletim sistemi çekirdeği servisin TCP/UDP soketi oluşturmasını bile yasaklar; buna rağmen aynı sunucudaki kendi backend servisiniz `/run/safellm/api.sock` üzerinden LLM'i çağırabilir.
