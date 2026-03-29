import numpy as np
import matplotlib.pyplot as plt

# Importando nossas classes dos outros arquivos
from modelos_regressao import ModeloMedia, MQOTradicional, MQORegularizado
from validacao import RandomSubsamplingValidation

# ==============================================================================
# PASSO 1: Visualização inicial dos dados
# ==============================================================================
print("Iniciando o script... Carregando dados (Passo 1)")
data = np.loadtxt("aerogerador (1).dat")

vento = data[:, :-1]
potencia = data[:, -1:]

plt.figure(1, figsize=(10, 6))
plt.scatter(vento, potencia, color='#D275FA', alpha=0.7, edgecolors='k')
plt.title('Gráfico de Espalhamento: Velocidade do Vento vs Potência')
plt.xlabel('Velocidade do Vento [m/s]')
plt.ylabel('Potência Gerada [kW]')
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('passo1_espalhamento.png', dpi=300, bbox_inches='tight')

# ==============================================================================
# PASSO 2: Organização dos dados em X e y
# ==============================================================================
X = data[:, :-1]  # Matriz R^(N x p)
y = data[:, -1:]  # Vetor R^(N x 1)

# ==============================================================================
# PASSO 3 e 4: Definição e Ajuste dos 6 Modelos
# ==============================================================================
print("Ajustando modelos e gerando gráfico das retas (Passos 3 e 4)")
lambdas = [0.25, 0.5, 0.75, 1]

modelos = {
    "Média da variável dependente": ModeloMedia(),
    "MQO tradicional": MQOTradicional(fit_intercept=True)
}

for l in lambdas:
    nome = f"MQO regularizado ({str(l).replace('.', ',')})"
    modelos[nome] = MQORegularizado(lambda_val=l, fit_intercept=True)

# Treinamento inicial apenas para o plot do Passo 4
for nome, modelo in modelos.items():
    modelo.fit(X, y)

# Visualização das retas
x_plot = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)

plt.figure(2, figsize=(12, 7))
plt.scatter(X, y, color='#D275FA', alpha=0.3, edgecolors='k', label='Dados Reais')

estilos = [
    ('green', '--'), ('blue', '-'), ('orange', '-.'), 
    ('red', ':'), ('purple', '-.'), ('brown', '--')
]

for (nome, modelo), (cor, estilo) in zip(modelos.items(), estilos):
    y_plot = modelo.predict(x_plot)
    plt.plot(x_plot, y_plot, color=cor, linestyle=estilo, linewidth=2.5, label=nome)

plt.title('Modelos de Regressão Linear Ajustados')
plt.xlabel('Velocidade do Vento [m/s]')
plt.ylabel('Potência Gerada [kW]')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# === NOVO: Travando os limites inferiores dos eixos no zero ===
plt.xlim(left=0)
plt.ylim(bottom=0)
# ==============================================================

plt.savefig('passo4_modelos_ajustados.png', dpi=300, bbox_inches='tight')

# ==============================================================================
# PASSO 5: Random Subsampling Validation (Coleta dos Dados)
# ==============================================================================
print("\nIniciando a validação (Random Subsampling - 500 rodadas)...")
validador = RandomSubsamplingValidation(R=500, test_size=0.20)

resultados_finais = {}

for nome, modelo in modelos.items():
    mse_list, r2_list = validador.avaliar_modelo(modelo, X, y)
    resultados_finais[nome] = {
        'MSE': mse_list, 
        'R2': r2_list
    }

print("Coleta de dados concluída!\n")

# ==============================================================================
# PASSO 6: Estatísticas, Tabela de Resultados e Gráficos Visuais
# ==============================================================================

nomes_modelos = list(resultados_finais.keys())
dados_mse_plot = []
dados_r2_plot = []

# ------------------------------------------------------------------------------
# TABELA 1: Resultados para a Métrica MSE
# ------------------------------------------------------------------------------
print("\n" + "="*95)
print("TABELA 1: Resultados para a métrica de desempenho - MSE")
print("="*95)
print(f"{'Modelos':<40} | {'Média':<10} | {'Desvio-Padrão':<14} | {'Maior Valor':<11} | {'Menor Valor':<11}")
print("-" * 95)

for nome in nomes_modelos:
    mse_list = resultados_finais[nome]['MSE']
    dados_mse_plot.append(mse_list) # Guardando para o plot
    
    media = np.mean(mse_list)
    desvio = np.std(mse_list)
    maior = np.max(mse_list)
    menor = np.min(mse_list)
    
    print(f"{nome:<40} | {media:<10.4f} | {desvio:<14.4f} | {maior:<11.4f} | {menor:<11.4f}")

# ------------------------------------------------------------------------------
# TABELA 2: Resultados para a Métrica R²
# ------------------------------------------------------------------------------
print("\n" + "="*95)
print("TABELA 2: Resultados para a métrica de desempenho - R²")
print("="*95)
print(f"{'Modelos':<40} | {'Média':<10} | {'Desvio-Padrão':<14} | {'Maior Valor':<11} | {'Menor Valor':<11}")
print("-" * 95)

for nome in nomes_modelos:
    r2_list = resultados_finais[nome]['R2']
    dados_r2_plot.append(r2_list) # Guardando para o plot
    
    media = np.mean(r2_list)
    desvio = np.std(r2_list)
    maior = np.max(r2_list)
    menor = np.min(r2_list)
    
    print(f"{nome:<40} | {media:<10.4f} | {desvio:<14.4f} | {maior:<11.4f} | {menor:<11.4f}")

print("\n" + "="*95 + "\n")

# 6.2 - Geração dos Gráficos (Boxplots Separados)

# === Figura 3: Boxplot do MSE ===
plt.figure(3, figsize=(10, 6))
plt.boxplot(dados_mse_plot, labels=nomes_modelos, patch_artist=True, boxprops=dict(facecolor='lightblue'))
plt.title('Distribuição Empírica: Erro Quadrático Médio (MSE)')
plt.ylabel('Erro Quadrático Médio (MSE)')
plt.tick_params(axis='x', rotation=30)
plt.grid(True, linestyle='--', alpha=0.5)
plt.yscale('log') 
plt.tight_layout()
plt.savefig('passo6_boxplot_mse.png', dpi=300, bbox_inches='tight')

# === Figura 4: Boxplot do R² ===
plt.figure(4, figsize=(10, 6))
plt.boxplot(dados_r2_plot, labels=nomes_modelos, patch_artist=True, boxprops=dict(facecolor='lightgreen'))
plt.title('Distribuição Empírica: Coeficiente de Determinação ($R^2$)')
plt.ylabel('Coeficiente de Determinação ($R^2$)')
plt.tick_params(axis='x', rotation=30)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('passo6_boxplot_r2.png', dpi=300, bbox_inches='tight')

print("\nTodas as figuras foram salvas no diretório atual.")
# Exibe todos os gráficos gerados de uma vez no final da execução
plt.show()