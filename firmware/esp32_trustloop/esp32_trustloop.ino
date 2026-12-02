#include <WiFi.h>
#include <Wire.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <PubSubClient.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <math.h>

// ---------- NETWORK & BROKER CONFIGURATION ----------
// Store real credentials in secrets.h (ignored by git) for local compilation
#if __has_include("secrets.h")
  #include "secrets.h"
#else
  const char* WIFI_SSID = "DEVAPRASATH";
  const char* WIFI_PASSWORD = "REDACTED_WIFI_PASSWORD";

  IPAddress MQTT_HOST(192, 168, 137, 1);
  const uint16_t MQTT_PORT = 1883;
  const char* MQTT_USER = "trustloop";
  const char* MQTT_PASSWORD = "REDACTED_MQTT_PASSWORD";
#endif

// ---------- DEVICE CONFIGURATION ----------
const char* NODE_ID = "node-01";
const char* MQTT_TOPIC = "trustloop/node-01/raw";

// DS18B20 shared OneWire bus
constexpr uint8_t ONE_WIRE_BUS = 4;

// Typical ESP32 DevKit I2C pins
constexpr uint8_t OLED_SDA = 21;
constexpr uint8_t OLED_SCL = 22;
constexpr uint8_t OLED_ADDRESS = 0x3C;

constexpr int SCREEN_WIDTH = 128;
constexpr int SCREEN_HEIGHT = 64;
constexpr int OLED_RESET = -1;

OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);
Adafruit_SSD1306 display(
  SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET
);

WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

// ---------- TIMING ----------
constexpr unsigned long SAMPLE_INTERVAL_MS = 2000;
constexpr unsigned long DISPLAY_INTERVAL_MS = 500;
constexpr unsigned long WIFI_RETRY_MS = 5000;
constexpr unsigned long MQTT_RETRY_MS = 3000;

unsigned long lastSample = 0;
unsigned long lastDisplay = 0;
unsigned long lastWiFiAttempt = 0;
unsigned long lastMqttAttempt = 0;

uint32_t sequenceNumber = 0;

float temperatureC[3] = {NAN, NAN, NAN};
bool sensorValid[3] = {false, false, false};

uint8_t sensorCount = 0;
bool oledReady = false;

// ---------- SENSOR VALIDATION ----------
bool validTemperature(float t) {
  return isfinite(t) &&
         t != DEVICE_DISCONNECTED_C &&
         t >= -55.0f &&
         t <= 125.0f &&
         t != 85.0f;
}

void readSensors() {
  sensors.requestTemperatures();

  sensorCount = sensors.getDeviceCount();

  for (uint8_t i = 0; i < 3; i++) {
    if (i < sensorCount) {
      float t = sensors.getTempCByIndex(i);
      sensorValid[i] = validTemperature(t);
      temperatureC[i] = sensorValid[i] ? t : NAN;
    } else {
      sensorValid[i] = false;
      temperatureC[i] = NAN;
    }
  }
}

// ---------- OLED ----------
void drawDisplay() {
  if (!oledReady) return;

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.println("TRUSTLOOP  node-01");

  display.print("WiFi: ");
  display.println(
    WiFi.status() == WL_CONNECTED ? "CONNECTED" : "OFFLINE"
  );

  display.print("MQTT: ");
  display.println(
    mqtt.connected() ? "CONNECTED" : "OFFLINE"
  );

  display.println("---------------------");

  for (uint8_t i = 0; i < 3; i++) {
    display.print("S");
    display.print(i + 1);
    display.print(": ");

    if (sensorValid[i]) {
      display.print(temperatureC[i], 2);
      display.println(" C");
    } else {
      display.println("INVALID / MISSING");
    }
  }

  display.println("---------------------");
  display.print("Detected: ");
  display.print(sensorCount);
  display.println("/3");

  display.display();
}

// ---------- WIFI ----------
void startWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  lastWiFiAttempt = millis();
  Serial.println("Starting Wi-Fi...");
}

void maintainWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  unsigned long now = millis();

  if (now - lastWiFiAttempt >= WIFI_RETRY_MS) {
    lastWiFiAttempt = now;
    Serial.println("Wi-Fi reconnect attempt");
    WiFi.reconnect();
  }
}

// ---------- MQTT ----------
void maintainMQTT() {
  if (WiFi.status() != WL_CONNECTED) return;

  if (mqtt.connected()) {
    mqtt.loop();
    return;
  }

  unsigned long now = millis();

  if (now - lastMqttAttempt < MQTT_RETRY_MS) return;

  lastMqttAttempt = now;

  char clientId[40];
  snprintf(
    clientId, sizeof(clientId),
    "trustloop-%llX",
    (unsigned long long)ESP.getEfuseMac()
  );

  Serial.print("Connecting to MQTT at ");
  Serial.println(MQTT_HOST);

  if (mqtt.connect(clientId, MQTT_USER, MQTT_PASSWORD)) {
    Serial.println("MQTT connected");
  } else {
    Serial.print("MQTT failed, state=");
    Serial.println(mqtt.state());
  }
}

// ---------- MQTT TELEMETRY ----------
void publishTelemetry() {
  if (!mqtt.connected()) return;

  char payload[400];

  // Invalid measurements are JSON null, never fabricated zero values.
  char t1[20], t2[20], t3[20];

  if (sensorValid[0]) snprintf(t1, sizeof(t1), "%.2f", temperatureC[0]);
  else snprintf(t1, sizeof(t1), "null");

  if (sensorValid[1]) snprintf(t2, sizeof(t2), "%.2f", temperatureC[1]);
  else snprintf(t2, sizeof(t2), "null");

  if (sensorValid[2]) snprintf(t3, sizeof(t3), "%.2f", temperatureC[2]);
  else snprintf(t3, sizeof(t3), "null");

  snprintf(
    payload, sizeof(payload),
    "{"
      "\"schema_version\":1,"
      "\"node_id\":\"%s\","
      "\"seq\":%lu,"
      "\"uptime_ms\":%lu,"
      "\"sensor_count\":%u,"
      "\"sensor_1_c\":%s,\"sensor_1_valid\":%s,"
      "\"sensor_2_c\":%s,\"sensor_2_valid\":%s,"
      "\"sensor_3_c\":%s,\"sensor_3_valid\":%s"
    "}",
    NODE_ID,
    (unsigned long)sequenceNumber,
    (unsigned long)millis(),
    sensorCount,
    t1, sensorValid[0] ? "true" : "false",
    t2, sensorValid[1] ? "true" : "false",
    t3, sensorValid[2] ? "true" : "false"
  );

  if (mqtt.publish(MQTT_TOPIC, payload)) {
    Serial.print("Published: ");
    Serial.println(payload);
    sequenceNumber++;
  } else {
    Serial.println("MQTT publish failed");
  }
}

void setup() {
  Serial.begin(115200);

  // Initialize sensors
  sensors.begin();

  // Initialize OLED
  Wire.begin(OLED_SDA, OLED_SCL);
  oledReady = display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDRESS);
  if (oledReady) {
    display.clearDisplay();
    display.display();
  }

  // MQTT configuration
  mqtt.setServer(MQTT_HOST, MQTT_PORT);

  // Initial Wi-Fi attempt
  startWiFi();
}

void loop() {
  maintainWiFi();
  maintainMQTT();

  unsigned long now = millis();

  if (now - lastDisplay >= DISPLAY_INTERVAL_MS) {
    lastDisplay = now;
    drawDisplay();
  }

  if (now - lastSample >= SAMPLE_INTERVAL_MS) {
    lastSample = now;
    readSensors();
    publishTelemetry();
  }
}

